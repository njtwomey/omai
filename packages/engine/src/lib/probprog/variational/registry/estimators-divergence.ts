/**
 * The estimator entries of the forward-KL family and the objectives other than the ELBO: `forwardKl` (the wake-phi step of
 * reweighted wake-sleep), `cubo` (the chi upper bound), `fDivergence` (the f-VI objective with a table of generators) and
 * `tailAdaptive` (importance weights adapted to their tail). They are kept in a file of their own and joined to the `estimators`
 * table, which lists them after the ELBO estimators. Each declares what its number is: `forwardKl` and `fDivergence` are not a
 * bound, `cubo` is an upper bound, `tailAdaptive` has a surrogate loss whose value is not what it reports.
 */

import { choice, dict, int, real } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { Verdict } from '../../inference/method.ts'
import { cuboElbo, fDivergenceElbo, fDivergences, tailAdaptiveElbo } from '../estimators/elbo-divergence.ts'
import { forwardKlElbo } from '../estimators/elbo-forward-kl.ts'
import { latentsVerdict } from './checks.ts'
import { defineEstimator, type EstimatorEntry } from './define.ts'

const numberOf = (c: Config, name: string, fallback: number): number => {
  const v = c[name]
  return typeof v === 'number' ? v : fallback
}
const choiceOf = <T extends string>(c: Config, name: string, fallback: T): T => {
  const v = c[name]
  return typeof v === 'string' ? (v as T) : fallback
}
const particles = (low: number, value: number): ReturnType<typeof int> =>
  int(low, 1024, { default: value, label: 'particles' })
const given = (c: Config): { readonly numParticles?: number } =>
  typeof c['numParticles'] === 'number' ? { numParticles: c['numParticles'] } : {}

const anyModel = (a: ModelAnalysis): Verdict => latentsVerdict(a)

/**
 * The entries of the forward-KL family, in the order the `estimators` table lists them after the ELBO estimators.
 *
 * @concept variational-inference
 */
export const divergenceEntries: readonly EstimatorEntry[] = [
  defineEstimator({
    name: 'forwardKl',
    summary:
      'the forward KL(p(z | x) || q) by self-normalised importance weighting of draws of the guide: the wake-phi step of reweighted wake-sleep',
    factory: 'forwardKlElbo',
    knobs: dict({
      numParticles: particles(2, 8),
      modelStep: choice(['none', 'wake'], {
        default: 'none',
        label: 'model step',
        description: "wake: also take the wake-theta gradient of the model's own parameters from the same draws",
      }),
    }),
    check: anyModel,
    bound: 'none',
    discrete: 'score',
    reparameterised: false,
    note: 'not a bound: the loss is a surrogate for the forward KL, whose minimiser matches the posterior moments (mass-covering); the number reported is the importance estimate of the log evidence of the draws, which is not what the fit maximises; the draws are held constant, so discrete guide sites work, and at least two particles are needed',
    make: (c) => forwardKlElbo({ ...given(c), modelStep: choiceOf<'none' | 'wake'>(c, 'modelStep', 'none') }),
  }),
  defineEstimator({
    name: 'cubo',
    summary: 'the chi upper bound CUBO_n on the log evidence, (1/n) log E_q[(p/q)^n], in the log-sum-exp form (CHIVI)',
    factory: 'cuboElbo',
    knobs: dict({
      order: real(1.05, 20, {
        default: 2,
        label: 'order n',
        description: 'the order of the bound (above 1); larger is more mass-covering and has heavier-tailed weights',
      }),
      numParticles: particles(2, 16),
      centreDecay: real(0, 0.999, {
        default: 0.9,
        label: 'centre decay',
        description:
          'the weight of the past in the reference that scales the step (0: the plain self-normalised gradient)',
      }),
    }),
    check: anyModel,
    bound: 'upper',
    discrete: 'none',
    reparameterised: true,
    note: 'the fit lowers the CUBO estimate, an upper bound on the log evidence for every guide; svi/elbo is minus that estimate (so larger is better for the loop) and svi/loss is the estimate; the K-sample estimate is biased low and can dip below the log evidence at a poor guide, tightening as K grows; the step is scaled by the mean weight of the batch over its running average, so a guide that narrows onto one draw takes smaller steps; a guide narrower than the posterior has an infinite bound, so start broad (the default initial scale of 1) or from a Laplace fit',
    make: (c) =>
      cuboElbo({ order: numberOf(c, 'order', 2), centreDecay: numberOf(c, 'centreDecay', 0.9), ...given(c) }),
  }),
  defineEstimator({
    name: 'fDivergence',
    summary:
      'the f-divergence of the posterior from the guide on self-normalised importance ratios, for a table of generators (f-VI)',
    factory: 'fDivergenceElbo',
    knobs: dict({
      generator: choice(Object.keys(fDivergences), {
        default: 'reverseKl',
        label: 'generator',
        description: 'the convex function of the divergence: reverseKl is the ELBO, forwardKl moment-matches',
      }),
      alpha: real(-3, 3, {
        default: 0.5,
        label: 'alpha',
        description: 'the order of the alpha generator (not 0 or 1)',
      }),
      numParticles: particles(2, 8),
      centreDecay: real(0, 0.999, {
        default: 0.9,
        label: 'centre decay',
        description: 'the weight of the past in the centre of the importance ratios (0: each batch centres itself)',
      }),
    }),
    check: anyModel,
    bound: 'none',
    discrete: 'none',
    reparameterised: true,
    note: 'not a bound: the number reported is minus the estimated divergence (zero for an exact guide, larger is better); the weights are divided by a running average of the mean weight of the batches, so the estimate is biased by O(1/K); a mass-covering objective estimated from the draws of the guide itself has no signal where the guide has no mass, so start from a guide that covers the posterior (a broad initial scale, or a Laplace or ELBO start); reverseKl has the gradient of the plain ELBO',
    make: (c) =>
      fDivergenceElbo({
        generator: choiceOf(c, 'generator', 'reverseKl'),
        alpha: numberOf(c, 'alpha', 0.5),
        centreDecay: numberOf(c, 'centreDecay', 0.9),
        ...given(c),
      }),
  }),
  defineEstimator({
    name: 'tailAdaptive',
    summary:
      'the mass-covering importance-weighted gradient with weights adapted to the tail of the importance weights (tail-adaptive f-divergence)',
    factory: 'tailAdaptiveElbo',
    knobs: dict({
      weights: choice(['pareto', 'rank'], {
        default: 'pareto',
        label: 'weights',
        description:
          'pareto: Pareto-smoothed importance weights to a tail-limited power (needs 25 particles); rank: the rank-based weights of Wang, Liu and Liu',
      }),
      beta: real(-4, -0.05, { default: -1, label: 'beta', description: 'the exponent of the rank weights' }),
      power: real(0, 2, {
        default: 0.5,
        label: 'power',
        description: 'the power of the Pareto-smoothed weights before the tail limits it (pareto only)',
      }),
      numParticles: particles(2, 32),
    }),
    check: anyModel,
    bound: 'surrogate',
    discrete: 'none',
    reparameterised: true,
    note: 'the number is the ELBO estimate of the draws; the loss is a surrogate whose gradient weights each particle by a tail-adaptive weight, so its value is not what the fit lowers (svi/surrogate)',
    make: (c) =>
      tailAdaptiveElbo({
        weights: choiceOf<'rank' | 'pareto'>(c, 'weights', 'pareto'),
        beta: numberOf(c, 'beta', -1),
        power: numberOf(c, 'power', 0.5),
        ...given(c),
      }),
  }),
]
