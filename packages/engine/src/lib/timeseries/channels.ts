/**
 * What the changepoint detector and the state-space filters can report while fitting, one value per observation: the
 * run-length posterior and what follows from it, the filtered moments, or the particle cloud. None of them answers about
 * new rows, so there are no predict channels. The interfaces give the type each channel is read as, and the tables
 * beside them are what the estimators declare.
 *
 * @index structure The typed channels of the time series estimators.
 */

import {
  type ChannelTable,
  type CountSteps,
  onlyWhen,
  type RealSteps,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

const { real, integer, float64, int32 } = stepChannels

/** What a fit of the changepoint detector can report. */
export interface BocpdFitChannels {
  readonly 'bocpd/change-probability': RealSteps
  readonly 'bocpd/map-run-length': CountSteps
  readonly 'bocpd/map-probability': RealSteps
  readonly 'bocpd/log-predictive': RealSteps
  readonly 'bocpd/log-evidence': RealSteps
  readonly 'bocpd/predictive-mean': RealSteps
  readonly 'bocpd/predictive-std': RealSteps
  readonly 'bocpd/hypotheses': CountSteps
  readonly 'bocpd/run-length': TensorSteps
}

/** The fit channels of `bocpdDetector`. */
export const BOCPD_FIT: ChannelTable<BocpdFitChannels> = {
  'bocpd/change-probability': real('p(a segment starts at this step)'),
  'bocpd/map-run-length': integer('the most probable run length'),
  'bocpd/map-probability': real('the probability of the most probable run length'),
  'bocpd/log-predictive': real('log p(y_t | y_1..y_{t-1})'),
  'bocpd/log-evidence': real('log p(y_1..y_t), the evidence so far', 'higher'),
  'bocpd/predictive-mean': real('E[y_t | y_1..y_{t-1}]'),
  'bocpd/predictive-std': real('the standard deviation of y_t given y_1..y_{t-1}'),
  'bocpd/hypotheses': integer('run lengths kept after pruning'),
  'bocpd/run-length': float64('p(r_t = r | y_1..y_t) for r = 0, 1, ... (entry 0 is 0)', 'runLengths'),
}

/** What a fit of a nonlinear Kalman filter can report. */
export interface NonlinearFilterFitChannels {
  readonly 'filter/mean': TensorSteps
  readonly 'filter/cov': TensorSteps
  readonly 'filter/predicted-mean': TensorSteps
  readonly 'filter/innovation': TensorSteps
  readonly 'filter/log-likelihood': RealSteps
  readonly 'filter/sigma-points': TensorSteps
  readonly 'filter/ensemble': TensorSteps
}

/** The fit channels of `nonlinearFilter`. */
export const NONLINEAR_FILTER_FIT: ChannelTable<NonlinearFilterFitChannels> = {
  'filter/mean': float64('the filtered mean after this observation', 'state'),
  'filter/cov': float64('the filtered covariance after this observation', 'state', 'state'),
  'filter/predicted-mean': float64('the mean predicted before this observation', 'state'),
  'filter/innovation': float64('the observation minus its prediction', 'observation'),
  'filter/log-likelihood': real('log p(z_1..t), Gaussian approximation', 'higher'),
  'filter/sigma-points': onlyWhen(
    'the unscented filter',
    float64('the sigma points of the posterior, before they are pushed through the dynamics', 'points', 'state'),
  ),
  'filter/ensemble': onlyWhen('the ensemble filter', float64('the analysis ensemble', 'members', 'state')),
}

/** What a fit of the particle filter can report. */
export interface ParticleFilterFitChannels {
  readonly 'pf/ess': RealSteps
  readonly 'pf/log-evidence': RealSteps
  readonly 'pf/resampled': CountSteps
  readonly 'pf/mean': TensorSteps
  readonly 'pf/weights': TensorSteps
  readonly 'pf/particles': TensorSteps
  readonly 'pf/ancestors': TensorSteps<'int32'>
}

/** The fit channels of `particleFilter`. */
export const PARTICLE_FILTER_FIT: ChannelTable<ParticleFilterFitChannels> = {
  'pf/ess': real('effective sample size before resampling'),
  'pf/log-evidence': real('running estimate of log p(z_1..t)', 'higher'),
  'pf/resampled': integer('1 when this step resampled, else 0'),
  'pf/mean': float64('the weighted mean of the particles', 'state'),
  'pf/weights': float64('the normalised weights after this step', 'particles'),
  'pf/particles': float64('the particles after this step', 'particles', 'state'),
  'pf/ancestors': int32('the index of the particle each one descends from at this step', 'particles'),
}
