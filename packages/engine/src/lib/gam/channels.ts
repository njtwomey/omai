/**
 * What the additive models can report: while fitting, what each iteration of the penalised fit records (the typed form of
 * the paths of its contract), or for the additive networks what the training records; for a query, what each term adds,
 * the linear predictor and its spread. The interfaces give the type each channel is read as, and the tables beside them
 * are what the estimators declare.
 *
 * @index structure The typed channels of the additive models.
 */

import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  onceChannel,
  onlyWhen,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { type GamOuterChannels, gamOuterChannels } from './outer.ts'
import { type GamChannels, gamChannels } from './pirls.ts'

const { real, float64 } = stepChannels

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** What a fit of a penalised additive model can report: its algorithm's channels, PIRLS's or the outer iteration's. */
export interface GamFitChannels extends PrefixedChannels<'solver', GamChannels & Pick<GamOuterChannels, 'gradNorm'>> {}

const { deviance, penalisedDeviance, edf, criterion, scale, ...pirls } = gamChannels

/** The fit channels of `gam` and `gamClassifier`: PIRLS's, with the outer iteration's gradient. */
export const GAM_FIT: ChannelTable<GamFitChannels> = prefixChannels('solver', {
  deviance,
  penalisedDeviance,
  edf,
  criterion,
  scale,
  gradNorm: gamOuterChannels.gradNorm,
  ...pirls,
})

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/** What lies behind a prediction of a penalised additive model. */
export interface GamPredictChannels {
  /** The partial effect of every term at each query (the intercept excluded) `[queries, terms]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The linear predictor: the intercept plus the contributions `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** The standard error of the linear predictor, from the Bayesian posterior covariance `[queries]`. */
  readonly 'query/std': Tensor<'float64'>
}

const contributions = onceChannel(
  'the partial effect of every term at each query',
  valueTypes.float64(['queries', 'terms']),
)

/** The predict channels of `gam` and `gamClassifier`. */
export const GAM_PREDICT: ChannelTable<GamPredictChannels> = {
  'query/contributions': contributions,
  'query/score': onceChannel('the linear predictor at each query', valueTypes.float64(['queries'])),
  'query/std': onceChannel('the standard error of the linear predictor', valueTypes.float64(['queries'])),
}

/** What lies behind a prediction of an additive network. */
export interface AdditivePredictChannels {
  /** The partial effect of every term of the first predictor at each query (centred) `[queries, terms]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The linear predictors at each query `[queries, predictors]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `additiveRegressor` and `additiveClassifier`. */
export const ADDITIVE_PREDICT: ChannelTable<AdditivePredictChannels> = {
  'query/contributions': onceChannel(
    'the partial effect of every term of the first predictor',
    valueTypes.float64(['queries', 'terms']),
  ),
  'query/score': onceChannel('the linear predictors at each query', valueTypes.float64(['queries', 'predictors'])),
}

/** {@link AdditivePredictChannels} of the distributional network, with the distribution's parameters. */
export interface AdditiveDistributionPredictChannels extends AdditivePredictChannels {
  /** The parameters of the distribution of each query on their natural scale `[queries, predictors]`. */
  readonly 'query/parameters': Tensor<'float64'>
}

/** The predict channels of `additiveDistribution`. */
export const ADDITIVE_DISTRIBUTION_PREDICT: ChannelTable<AdditiveDistributionPredictChannels> = {
  ...ADDITIVE_PREDICT,
  'query/parameters': onceChannel(
    'the parameters of the distribution of each query on their natural scale',
    valueTypes.float64(['queries', 'predictors']),
  ),
}
