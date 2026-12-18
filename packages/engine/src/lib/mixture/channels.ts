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
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const { real, float64 } = stepChannels

/** What every mixture reports of its parameters and responsibilities. */
export interface ComponentFitChannels {
  readonly 'solver/change': RealSteps
  readonly 'solver/responsibilities': TensorSteps
  readonly 'solver/means': TensorSteps
  readonly 'solver/weights': TensorSteps
  readonly 'solver/covariances': TensorSteps
}

/** What a fit of `gaussianMixture` can report, one value per EM step. */
export interface GaussianMixtureFitChannels extends ComponentFitChannels {
  readonly 'solver/logLikelihood': RealSteps
}

/** What a fit of `bayesianGaussianMixture` can report, one value per step of the coordinate ascent. */
export interface BayesianMixtureFitChannels extends ComponentFitChannels {
  readonly 'solver/lowerBound': RealSteps
}

const components: ChannelTable<ComponentFitChannels> = {
  'solver/change': real('how much the objective moved this step', 'lower'),
  'solver/responsibilities': float64('the posterior of each component for each row', 'rows', 'components'),
  'solver/means': float64('the component means', 'components', 'features'),
  'solver/weights': float64('the mixing weights', 'components'),
  'solver/covariances': float64('the component covariances', 'components', 'features', 'features'),
}

/** The fit channels of `gaussianMixture`. */
export const GAUSSIAN_MIXTURE_FIT: ChannelTable<GaussianMixtureFitChannels> = {
  'solver/logLikelihood': real('mean log likelihood per row under the parameters before this step', 'higher'),
  ...components,
}

/** The fit channels of `bayesianGaussianMixture`. */
export const BAYESIAN_MIXTURE_FIT: ChannelTable<BayesianMixtureFitChannels> = {
  'solver/lowerBound': real('the variational lower bound (up to a constant)', 'higher'),
  ...components,
}

/** What a fit of `mixtureDiscriminant` can report, one value per EM step. */
export interface MixtureDiscriminantFitChannels extends ComponentFitChannels {
  readonly 'solver/logLikelihood': RealSteps
}

/** The fit channels of `mixtureDiscriminant`: the subclasses of the first class come first. */
export const MIXTURE_DISCRIMINANT_FIT: ChannelTable<MixtureDiscriminantFitChannels> = {
  'solver/logLikelihood': real('mean log density per row of the row and its class together', 'higher'),
  ...components,
}

/** What a fit of `semiSupervisedMixture` can report, one value per EM step. */
export interface SemiSupervisedFitChannels extends ComponentFitChannels {
  readonly 'solver/logLikelihood': RealSteps
}

/** The fit channels of `semiSupervisedMixture`: one component per class. */
export const SEMI_SUPERVISED_FIT: ChannelTable<SemiSupervisedFitChannels> = {
  'solver/logLikelihood': real('the log likelihood per unit of row weight, labelled and unlabelled together', 'higher'),
  ...components,
}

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
