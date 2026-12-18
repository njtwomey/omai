/**
 * What the Gaussian mixtures can report: while fitting, the likelihood or the bound and the parameters and
 * responsibilities of each step; for a query, what each component says of each row before they are normalised. The
 * interfaces give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the Gaussian mixtures.
 */

import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  onceChannel,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

/** What `gaussianEmAlgorithm` writes. */
export interface GaussianEmChannels {
  readonly logLikelihood: RealSteps
  readonly change: RealSteps
  readonly responsibilities: TensorSteps<'float64'>
  readonly means: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
  readonly covariances: TensorSteps<'float64'>
}

/**
 * The channels of `gaussianEmAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { gaussianEmChannels } from 'omai-engine/mixture'
 * Object.keys(gaussianEmChannels).length // => 6
 * ```
 */
export const gaussianEmChannels: ChannelTable<GaussianEmChannels> = {
  logLikelihood: stepChannels.real(
    'mean log likelihood per row under the parameters before this step',
    'higher',
    'objective',
  ),
  change: stepChannels.real('how much the mean log likelihood moved this step', 'lower', 'change'),
  responsibilities: withRole('state', stepChannels.float64('the posterior of each component for each row', 'n', 'k')),
  means: withRole('param', stepChannels.float64('the component means', 'k', 'd')),
  weights: withRole('param', stepChannels.float64('the mixing weights', 'k')),
  covariances: withRole('param', stepChannels.float64('the component covariances, row-major', 'k', 'd', 'd')),
}

/** What `variationalMixtureAlgorithm` writes. */
export interface VariationalMixtureChannels {
  readonly lowerBound: RealSteps
  readonly change: RealSteps
  readonly responsibilities: TensorSteps<'float64'>
  readonly means: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
  readonly covariances: TensorSteps<'float64'>
}

/**
 * The channels of `variationalMixtureAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { variationalMixtureChannels } from 'omai-engine/mixture'
 * Object.keys(variationalMixtureChannels).length // => 6
 * ```
 */
export const variationalMixtureChannels: ChannelTable<VariationalMixtureChannels> = {
  lowerBound: stepChannels.real('the variational lower bound (up to a constant)', 'higher', 'evidence'),
  change: stepChannels.real('how much the lower bound moved this step', 'lower', 'change'),
  responsibilities: withRole('state', stepChannels.float64('the posterior of each component for each row', 'n', 'k')),
  means: withRole('param', stepChannels.float64('the posterior means of the components', 'components', 'dims')),
  weights: withRole('param', stepChannels.float64('the expected mixing weights', 'components')),
  covariances: withRole('param', stepChannels.float64('the component covariances, row-major', 'k', 'd', 'd')),
}

/** What `mixtureDiscriminantAlgorithm` writes. */
export interface MixtureDiscriminantChannels {
  readonly logLikelihood: RealSteps
  readonly change: RealSteps
  readonly responsibilities: TensorSteps<'float64'>
  readonly means: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
  readonly covariances: TensorSteps<'float64'>
}

/**
 * The channels of `mixtureDiscriminantAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { mixtureDiscriminantChannels } from 'omai-engine/mixture'
 * Object.keys(mixtureDiscriminantChannels).slice(0, 2) // => ['logLikelihood', 'change']
 * ```
 */
export const mixtureDiscriminantChannels: ChannelTable<MixtureDiscriminantChannels> = {
  logLikelihood: stepChannels.real('mean log density per row of the row and its class together', 'higher', 'objective'),
  change: stepChannels.real('how much the log likelihood moved this step', 'lower', 'change'),
  responsibilities: withRole('state', stepChannels.float64('the share of each row taken by each subclass', 'n', 'c')),
  means: withRole('param', stepChannels.float64('the subclass means, class by class', 'c', 'd')),
  weights: withRole('param', stepChannels.float64('the share of all rows in each subclass', 'c')),
  covariances: withRole('param', stepChannels.float64('the covariance of each subclass', 'c', 'd', 'd')),
}

/** What every mixture fitted by EM reports of its parameters and responsibilities. */
export interface ComponentFitChannels extends PrefixedChannels<'solver', Omit<GaussianEmChannels, 'logLikelihood'>> {}

/** What a fit of `gaussianMixture` can report, one value per EM step: the EM's channels. */
export interface GaussianMixtureFitChannels extends PrefixedChannels<'solver', GaussianEmChannels> {}

/** What a fit of `bayesianGaussianMixture` can report, one value per step of the coordinate ascent. */
export interface BayesianMixtureFitChannels extends PrefixedChannels<'solver', VariationalMixtureChannels> {}

/** The fit channels of `gaussianMixture`. */
export const GAUSSIAN_MIXTURE_FIT: ChannelTable<GaussianMixtureFitChannels> = prefixChannels(
  'solver',
  gaussianEmChannels,
)

/** The fit channels of `bayesianGaussianMixture`. */
export const BAYESIAN_MIXTURE_FIT: ChannelTable<BayesianMixtureFitChannels> = prefixChannels(
  'solver',
  variationalMixtureChannels,
)

/** What a fit of `mixtureDiscriminant` can report, one value per EM step. */
export interface MixtureDiscriminantFitChannels extends PrefixedChannels<'solver', MixtureDiscriminantChannels> {}

/** The fit channels of `mixtureDiscriminant`: the subclasses of the first class come first. */
export const MIXTURE_DISCRIMINANT_FIT: ChannelTable<MixtureDiscriminantFitChannels> = prefixChannels(
  'solver',
  mixtureDiscriminantChannels,
)

/** What a fit of `semiSupervisedMixture` can report, one value per EM step: the EM's channels, one component per class. */
export interface SemiSupervisedFitChannels extends GaussianMixtureFitChannels {}

/** The fit channels of `semiSupervisedMixture`: one component per class. */
export const SEMI_SUPERVISED_FIT: ChannelTable<SemiSupervisedFitChannels> = GAUSSIAN_MIXTURE_FIT

/** What lies behind an answer of `mixtureDiscriminant`. */
export interface MixtureDiscriminantPredictChannels {
  readonly 'query/logJoint': Tensor<'float64'>
  readonly 'query/score': Tensor<'float64'>
  readonly 'query/subclassProba': Tensor<'float64'>
}

/** The predict channels of `mixtureDiscriminant`. */
export const MIXTURE_DISCRIMINANT_PREDICT: ChannelTable<MixtureDiscriminantPredictChannels> = {
  'query/logJoint': onceChannel(
    'the log of the class prior, the subclass weight and its density, per query and subclass',
    valueTypes.float64(['queries', 'components']),
  ),
  'query/score': onceChannel(
    'the log joint of each query and class: the subclasses of the class summed',
    valueTypes.float64(['queries', 'classes']),
  ),
  'query/subclassProba': onceChannel(
    'the posterior of every subclass of every class for each query',
    valueTypes.float64(['queries', 'components']),
  ),
}

/** What lies behind an answer of a mixture. */
export interface MixturePredictChannels {
  /**
   * The log of each component's weight times its density at each query (for the variational mixture, its expectation
   * under the posterior) `[queries, components]`: the responsibilities are its softmax over the components and the log
   * density its log-sum-exp.
   */
  readonly 'query/logJoint': Tensor<'float64'>
}

/** The predict channels of the mixtures. */
export const MIXTURE_PREDICT: ChannelTable<MixturePredictChannels> = {
  'query/logJoint': onceChannel(
    'the log joint of each component and query, before normalising',
    valueTypes.float64(['queries', 'components']),
  ),
}
