/**
 * The mixture estimators on the iterative base: `gaussianMixture` (scikit-learn's `GaussianMixture`, EM with `nInit`
 * restarts) and `bayesianGaussianMixture` (`BayesianGaussianMixture`, variational inference), over the traced
 * algorithms of `gaussian.ts` and `variational.ts`. A fitted mixture predicts the most responsible component, gives the
 * responsibilities, the per-row log density (`scoreSamples`) and its mean (`score`), and for the maximum-likelihood
 * mixture the information criteria (`bic`, `aic`). Nothing is recorded unless switched on (`withObservables`).
 */

import {
  type Chain,
  type LearnData,
  type ObservableEstimator,
  observable,
  type PredictChain,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { choice, dict, int } from '../space/index.ts'
import { fromStorage, type Tensor, type TensorLike, tensor } from '../tensor/index.ts'
import {
  BAYESIAN_MIXTURE_FIT,
  type BayesianMixtureFitChannels,
  GAUSSIAN_MIXTURE_FIT,
  type GaussianMixtureFitChannels,
  MIXTURE_PREDICT,
  type MixturePredictChannels,
} from './channels.ts'
import {
  type CovarianceType,
  componentLabels,
  componentLogDensities,
  type GaussianEmState,
  gaussianEmAlgorithm,
  initialMixture,
  initialResponsibilities,
  type MixtureInit,
  mixtureParameterCount,
  mixturePosterior,
  normaliseLogDensities,
} from './gaussian.ts'
import {
  expectedWeights,
  type VariationalState,
  variationalLogJoint,
  variationalMixtureAlgorithm,
  variationalPriors,
  variationalResponsibilities,
  type WeightPrior,
} from './variational.ts'

const argmaxRows = (resp: readonly (readonly number[])[]): Tensor => tensor(componentLabels(resp))

const matrixOf = (rows: readonly (readonly number[])[], k: number): Tensor<'float64'> =>
  fromStorage(Float64Array.from(rows.flat()), [rows.length, k], 'float64') as Tensor<'float64'>

/** The answers of a mixture's query. */
export interface MixtureAnswers {
  /** The most responsible component of each query `[queries]`, what `predict` returns. */
  readonly predicted: Tensor
  /** The responsibilities `[queries, components]`, what `predictProba` returns. */
  readonly proba: Tensor
  /** The log density of each query `[queries]`, what `scoreSamples` returns. */
  readonly logDensity: Tensor
}

/** The chain of a mixture: the log joint of the components, normalised into the answers. */
const chainOf =
  (components: number, logJoint: (x: TensorLike) => number[][]): Chain<MixtureAnswers, MixturePredictChannels> =>
  (x, step) => {
    const joint = step('logJoint', () => logJoint(x))
    const posterior = step('posterior', () => normaliseLogDensities(joint()))
    return {
      answers: {
        predicted: step('predicted', () => argmaxRows(posterior().resp)),
        proba: step('proba', () => matrixOf(posterior().resp, components)),
        logDensity: step('logDensity', () => tensor(posterior().logNorm)),
      },
      channels: { 'query/logJoint': step('logJointMatrix', () => matrixOf(joint(), components)) },
    }
  }

/** The answers of a chain as the verbs that return them. */
const answersOf = (chain: (x: TensorLike) => PredictChain<MixtureAnswers, MixturePredictChannels>) => ({
  predict: (x: TensorLike): Tensor => chain(x).answers.predicted(),
  predictProba: (x: TensorLike): Tensor => chain(x).answers.proba(),
  scoreSamples: (x: TensorLike): Tensor => chain(x).answers.logDensity(),
})

/** The fitted parameters of {@link gaussianMixture}: weights, means and covariances as full matrices, and the fit's summary. */
export type GaussianMixtureParams = {
  readonly weights: number[]
  readonly means: number[][]
  /** Component covariances `[k][d][d]` (the shared one repeated for `tied`, diagonal for `diag` and `spherical`). */
  readonly covariances: number[][][]
  readonly covarianceType: CovarianceType
  /** The mean log likelihood per row of the training data under these parameters. */
  readonly logLikelihood: number
}

/** The verbs of a fitted Gaussian mixture. */
export interface GaussianMixtureVerbs {
  /** The most responsible component of each row `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The responsibilities `[m, k]`. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** The log density of each row under the mixture `[m]` (scikit-learn's `score_samples`). */
  readonly scoreSamples: (x: TensorLike) => Tensor
  /** The mean log likelihood per row (scikit-learn's `score`; higher is better). */
  readonly score: (data: LearnData) => number
  /** The Bayesian information criterion of the rows (lower is better). */
  readonly bic: (x: TensorLike) => number
  /** The Akaike information criterion of the rows (lower is better). */
  readonly aic: (x: TensorLike) => number
  readonly nFeaturesIn: number
}

const gaussianMixtureVerbs = (
  p: GaussianMixtureParams,
  chain: (x: TensorLike) => PredictChain<MixtureAnswers, MixturePredictChannels>,
): GaussianMixtureVerbs => {
  const d = p.means[0]?.length ?? 0
  const k = p.weights.length
  const post = (x: TensorLike): { readonly resp: number[][]; readonly logNorm: number[] } => mixturePosterior(x, p)
  const information = (x: TensorLike, penalty: (n: number) => number): number => {
    const { logNorm } = post(x)
    const n = logNorm.length
    const total = logNorm.reduce((a, v) => a + v, 0)
    return -2 * total + mixtureParameterCount(k, d, p.covarianceType) * penalty(n)
  }
  return {
    ...answersOf(chain),
    score: (data) => {
      const { logNorm } = post(data.x)
      return logNorm.reduce((a, v) => a + v, 0) / logNorm.length
    },
    bic: (x) => information(x, Math.log),
    aic: (x) => information(x, () => 2),
    nFeaturesIn: d,
  }
}

/** Hyperparameters of {@link gaussianMixture}. */
export interface GaussianMixtureHyper {
  /** The number of components (default 1). */
  readonly nComponents: number
  /** How covariances are shared and shaped (default `full`). */
  readonly covarianceType: CovarianceType
  /** The tolerance on the change of the mean log likelihood (default 1e-3). */
  readonly tol: number
  /** Added to every covariance diagonal (default 1e-6). */
  readonly regCovar: number
  /** The step budget, one EM iteration each (default 100). */
  readonly maxIterations: number
  /** Restarts from different starts; the highest likelihood wins (default 1; given parameters run once). */
  readonly nInit: number
  /** The start: `kmeans` (default), `random` responsibilities, or given weights, means and covariances. */
  readonly init: MixtureInit
}

/**
 * A Gaussian mixture by expectation-maximisation (scikit-learn's `GaussianMixture`) on the iterative base: full, tied,
 * diagonal or spherical covariances, a k-means or random start (or given parameters), `nInit` restarts keeping the
 * highest likelihood. The fitted value predicts components, gives responsibilities (`predictProba`), the per-row log
 * density (`scoreSamples`), the mean log likelihood (`score`) and `bic` and `aic`. `.session(data)` steps the EM.
 *
 * @index estimator Gaussian mixture by EM: predict, predictProba, scoreSamples, bic, aic.
 * @example
 * ```ts
 * import { gaussianMixture } from 'omai-engine/mixture'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.2], [-0.1], [10], [10.2], [9.9]]
 * const f = gaussianMixture({ nComponents: 2 }).fit({ x })
 * toFlat(f.predict([[0.1], [10.1]])).length // => 2
 * f.bic(x) < gaussianMixture({ nComponents: 1 }).fit({ x }).bic(x) // => true
 * ```
 */
export const gaussianMixture: EstimatorFactory<
  ObservableEstimator<
    GaussianMixtureHyper,
    GaussianEmState,
    GaussianMixtureParams,
    GaussianMixtureVerbs,
    string,
    MixtureAnswers,
    GaussianMixtureFitChannels,
    MixturePredictChannels
  >
> = estimatorFactory(
  observable<
    GaussianMixtureHyper,
    GaussianEmState,
    GaussianMixtureParams,
    GaussianMixtureVerbs,
    string,
    MixtureAnswers,
    GaussianMixtureFitChannels,
    MixturePredictChannels
  >({
    name: 'mixture/gaussian',
    kind: 'clusterer',
    channels: { fit: GAUSSIAN_MIXTURE_FIT, predict: MIXTURE_PREDICT },
    chain: (p) => chainOf(p.weights.length, (x) => componentLogDensities(x, p.weights, p.means, p.covariances)),
    defaults: {
      nComponents: 1,
      covarianceType: 'full',
      tol: 1e-3,
      regCovar: 1e-6,
      maxIterations: 100,
      nInit: 1,
      init: 'kmeans',
    },
    hyperSpace: (h) =>
      dict({
        nComponents: int(1, 12, { default: h.nComponents, label: 'components' }),
        covarianceType: choice(['full', 'tied', 'diag', 'spherical'] as const, { default: h.covarianceType }),
      }),
    algorithm: (data, h, key) =>
      gaussianEmAlgorithm(
        data.x,
        initialMixture(
          data.x,
          { nComponents: h.nComponents, covarianceType: h.covarianceType, regCovar: h.regCovar, init: h.init },
          key,
        ),
        { covarianceType: h.covarianceType, regCovar: h.regCovar, tol: h.tol },
      ),
    maxSteps: (h) => h.maxIterations,
    restarts: {
      count: (h) => (typeof h.init === 'string' ? h.nInit : 1),
      better: (a, b) => a.logLikelihood > b.logLikelihood,
    },
    params: (s, data, h) => {
      const p = { weights: s.weights, means: s.means, covariances: s.covariances, covarianceType: h.covarianceType }
      const { logNorm } = mixturePosterior(data.x, p)
      return { ...p, logLikelihood: logNorm.reduce((a, v) => a + v, 0) / logNorm.length }
    },
    verbs: (p, _h, chain) => gaussianMixtureVerbs(p, chain),
  }),
  {
    nComponents: 'number',
    covarianceType: ['full', 'tied', 'diag', 'spherical'],
    tol: 'number',
    regCovar: 'number',
    maxIterations: 'number',
    nInit: 'number',
    init: 'any',
  },
)

/** The variational posterior as plain data (the fields of `VariationalPosterior`, as a type with the shape JSON needs). */
export type PosteriorData = {
  readonly concentration: number[] | [number[], number[]]
  readonly meanPrecision: number[]
  readonly means: number[][]
  readonly degreesOfFreedom: number[]
  readonly covariances: number[][][]
}

/** The fitted parameters of {@link bayesianGaussianMixture}: the expected weights, the posterior and the lower bound. */
export type BayesianMixtureParams = {
  /** The expected mixing weights. */
  readonly weights: number[]
  readonly means: number[][]
  readonly covariances: number[][][]
  readonly weightPrior: WeightPrior
  readonly posterior: PosteriorData
}

/** The verbs of a fitted Bayesian Gaussian mixture. */
export interface BayesianMixtureVerbs {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  /** The log of the expected joint, summed over components (scikit-learn's `score_samples`), `[m]`. */
  readonly scoreSamples: (x: TensorLike) => Tensor
  /** The mean of `scoreSamples` over the rows. */
  readonly score: (data: LearnData) => number
  readonly nFeaturesIn: number
}

const bayesianMixtureVerbs = (
  p: BayesianMixtureParams,
  chain: (x: TensorLike) => PredictChain<MixtureAnswers, MixturePredictChannels>,
): BayesianMixtureVerbs => {
  return {
    ...answersOf(chain),
    score: (data) => {
      const { logNorm } = variationalResponsibilities(data.x, p.posterior)
      return logNorm.reduce((a, v) => a + v, 0) / logNorm.length
    },
    nFeaturesIn: p.means[0]?.length ?? 0,
  }
}

/** Hyperparameters of {@link bayesianGaussianMixture}. */
export interface BayesianMixtureHyper {
  /** The number of components, an upper bound the data may leave unused (default 1). */
  readonly nComponents: number
  readonly covarianceType: CovarianceType
  /** `dirichlet_process` (default) or `dirichlet_distribution`. */
  readonly weightPrior: WeightPrior
  /** The weight concentration prior (default `1 / nComponents`). */
  readonly weightConcentrationPrior?: number
  /** The precision prior on the means (default 1). */
  readonly meanPrecisionPrior?: number
  /** The Wishart degrees of freedom prior (default the number of features). */
  readonly degreesOfFreedomPrior?: number
  readonly tol: number
  readonly regCovar: number
  readonly maxIterations: number
  /** Restarts; the highest lower bound wins (default 1). */
  readonly nInit: number
  /** The initial responsibilities: `kmeans` (default) or `random`. */
  readonly init: 'kmeans' | 'random'
}

/**
 * A Bayesian Gaussian mixture by variational inference (scikit-learn's `BayesianGaussianMixture`) on the iterative
 * base: a Dirichlet or Dirichlet-process prior on the weights lets the data switch off components it does not need
 * (read `params.weights`), with data-dependent Normal-Wishart priors. `.session(data)` steps the coordinate ascent.
 *
 * @index estimator Bayesian Gaussian mixture by variational inference; unused components fade out.
 * @example
 * ```ts
 * import { bayesianGaussianMixture } from 'omai-engine/mixture'
 * const x = [[0], [0.2], [-0.1], [0.1], [10], [10.2], [9.9], [10.1]]
 * const f = bayesianGaussianMixture({ nComponents: 3, weightConcentrationPrior: 0.01 }).fit({ x })
 * f.params.weights.length // => 3
 * ```
 */
export const bayesianGaussianMixture: EstimatorFactory<
  ObservableEstimator<
    BayesianMixtureHyper,
    VariationalState,
    BayesianMixtureParams,
    BayesianMixtureVerbs,
    string,
    MixtureAnswers,
    BayesianMixtureFitChannels,
    MixturePredictChannels
  >
> = estimatorFactory(
  observable<
    BayesianMixtureHyper,
    VariationalState,
    BayesianMixtureParams,
    BayesianMixtureVerbs,
    string,
    MixtureAnswers,
    BayesianMixtureFitChannels,
    MixturePredictChannels
  >({
    name: 'mixture/bayesian-gaussian',
    kind: 'clusterer',
    channels: { fit: BAYESIAN_MIXTURE_FIT, predict: MIXTURE_PREDICT },
    chain: (p) => chainOf(p.weights.length, (x) => variationalLogJoint(x, p.posterior)),
    defaults: {
      nComponents: 1,
      covarianceType: 'full',
      weightPrior: 'dirichlet_process',
      tol: 1e-3,
      regCovar: 1e-6,
      maxIterations: 100,
      nInit: 1,
      init: 'kmeans',
    },
    hyperSpace: (h) =>
      dict({
        nComponents: int(1, 12, { default: h.nComponents, label: 'components' }),
        covarianceType: choice(['full', 'tied', 'diag', 'spherical'] as const, { default: h.covarianceType }),
        weightPrior: choice(['dirichlet_process', 'dirichlet_distribution'] as const, { default: h.weightPrior }),
      }),
    algorithm: (data, h, key) =>
      variationalMixtureAlgorithm(
        data.x,
        initialResponsibilities(data.x, h.nComponents, h.init, key),
        variationalPriors(data.x, h.nComponents, {
          covarianceType: h.covarianceType,
          ...(h.weightConcentrationPrior === undefined ? {} : { weightConcentration: h.weightConcentrationPrior }),
          ...(h.meanPrecisionPrior === undefined ? {} : { meanPrecision: h.meanPrecisionPrior }),
          ...(h.degreesOfFreedomPrior === undefined ? {} : { degreesOfFreedom: h.degreesOfFreedomPrior }),
        }),
        { weightPrior: h.weightPrior, covarianceType: h.covarianceType, regCovar: h.regCovar, tol: h.tol },
      ),
    maxSteps: (h) => h.maxIterations,
    restarts: { count: (h) => h.nInit, better: (a, b) => a.lowerBound > b.lowerBound },
    params: (s, _data, h) => ({
      weights: expectedWeights(s.posterior),
      means: s.posterior.means,
      covariances: s.posterior.covariances,
      weightPrior: h.weightPrior,
      posterior: s.posterior,
    }),
    verbs: (p, _h, chain) => bayesianMixtureVerbs(p, chain),
  }),
  {
    nComponents: 'number',
    covarianceType: ['full', 'tied', 'diag', 'spherical'],
    weightPrior: ['dirichlet_distribution', 'dirichlet_process'],
    weightConcentrationPrior: 'number',
    meanPrecisionPrior: 'number',
    degreesOfFreedomPrior: 'number',
    tol: 'number',
    regCovar: 'number',
    maxIterations: 'number',
    nInit: 'number',
    init: ['kmeans', 'random'],
  },
)
