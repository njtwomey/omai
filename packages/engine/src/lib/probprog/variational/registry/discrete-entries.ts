/**
 * The entries of the `estimators` and `guides` tables for discrete latents: the automatic discrete guide (`autoDiscrete`), the
 * estimator that chooses between summing the discrete sites out and the score function (`traceDiscrete`), the multi-sample
 * score-function estimator with leave-one-out baselines (`vimco`), the Concrete relaxation (`relaxed`) and the straight-through
 * estimator (`straightThrough`). Each says what its objective is (`bound`) and how it treats the discrete sites
 * (`discrete`): the relaxed objective is the ELBO of a different model, so it is declared `none`, and the straight-through one
 * reports the ELBO of the discrete guide with a biased gradient, so it is declared `lower` with a note. They are kept in a file of their
 * own and joined to the tables by `estimators.ts` and `guides.ts`.
 */

import { choice, dict, int, real } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import { discreteElbo, relaxedElbo, straightThroughElbo } from '../estimators/elbo-relaxed.ts'
import { vimcoElbo } from '../estimators/elbo-vimco.ts'
import { autoDiscrete } from '../guides/guides-discrete.ts'
import { anyLatentVerdict, discreteGuideVerdict, relaxableVerdict } from './checks-discrete.ts'
import { defineEstimator, defineGuide, type EstimatorEntry, type GuideEntry } from './define.ts'

const numberOf = (c: Config, name: string, fallback: number): number => {
  const v = c[name]
  return typeof v === 'number' ? v : fallback
}
const choiceOf = <T extends string>(c: Config, name: string, fallback: T): T => {
  const v = c[name]
  return typeof v === 'string' ? (v as T) : fallback
}
const particles = (c: Config): { readonly numParticles?: number } =>
  typeof c['numParticles'] === 'number' ? { numParticles: c['numParticles'] } : {}

// The knobs of the temperature schedule, shared by the two relaxations.
const temperatureKnobs = {
  temperature: real(0.01, 10, {
    log: true,
    default: 1,
    label: 'temperature',
    description: 'of the relaxed draws at the first step: high is smooth and far from discrete, low is close and noisy',
  }),
  temperatureEnd: real(0.01, 10, {
    log: true,
    default: 0.25,
    label: 'final temperature',
    description: 'the temperature reached after the annealing steps (equal to the first: no annealing)',
  }),
  annealSteps: int(1, 1_000_000, {
    default: 1000,
    label: 'annealing steps',
    description: 'steps over which the temperature moves',
  }),
  anneal: choice(['exponential', 'linear'], {
    default: 'exponential',
    label: 'annealing',
    description: 'the way the temperature moves',
  }),
  numParticles: int(1, 256, { default: 4, label: 'particles' }),
}

const schedule = (c: Config): Parameters<typeof relaxedElbo>[0] => ({
  temperature: numberOf(c, 'temperature', 1),
  temperatureEnd: numberOf(c, 'temperatureEnd', 0.25),
  annealSteps: numberOf(c, 'annealSteps', 1000),
  anneal: choiceOf(c, 'anneal', 'exponential'),
  numParticles: numberOf(c, 'numParticles', 4),
})

/**
 * The estimator entries for discrete latents, which `estimators` appends to its own.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { discreteEstimatorEntries } from 'omai-engine/probprog/variational'
 * discreteEstimatorEntries.map((e) => e.name) // => ['traceDiscrete', 'vimco', 'relaxed', 'straightThrough']
 * ```
 */
export const discreteEstimatorEntries: readonly EstimatorEntry[] = [
  defineEstimator({
    name: 'traceDiscrete',
    summary:
      'the ELBO for a guide with discrete sites: summed over their joint states when they fit in `maxCells`, else the Rao-Blackwellised score function with a baseline',
    factory: 'discreteElbo',
    knobs: dict({
      numParticles: int(1, 256, { default: 1, label: 'particles' }),
      maxCells: int(1, 100_000, {
        default: 256,
        label: 'most joint states',
        description: 'summed over per particle when the guide has no more; the score function otherwise',
      }),
      baseline: choice(['none', 'decay', 'leaveOneOut', 'learned'], {
        default: 'decay',
        label: 'baseline',
        description: 'the control variate of each score term, when the score function is used',
      }),
      baselineDecay: real(0, 0.999, { default: 0.9, label: 'baseline decay' }),
    }),
    check: anyLatentVerdict,
    bound: 'lower',
    discrete: 'enumerate',
    reparameterised: false,
    note: 'the choice between summing over the cells and the score function is made once, at the first estimate, from the cells of the guide (svi/diag/enumerated is 1 or 0); both estimate the same ELBO, so the choice changes the variance and the cost and not the objective',
    make: (c) =>
      discreteElbo({
        ...particles(c),
        maxCells: numberOf(c, 'maxCells', 256),
        baseline: choiceOf(c, 'baseline', 'decay'),
        baselineDecay: numberOf(c, 'baselineDecay', 0.9),
      }),
  }),
  defineEstimator({
    name: 'vimco',
    summary:
      'the importance-weighted bound of K draws with the score function for discrete sites and a leave-one-out baseline per draw (VIMCO)',
    factory: 'vimcoElbo',
    knobs: dict({
      numParticles: int(2, 256, { default: 5, label: 'particles', description: 'K of the K-sample bound' }),
      baseline: choice(['vimco', 'none'], {
        default: 'vimco',
        label: 'baseline',
        description:
          'vimco: the bound with the draw replaced by the geometric mean of the others; none: the plain multi-sample score function',
      }),
    }),
    check: anyLatentVerdict,
    bound: 'lower',
    discrete: 'score',
    reparameterised: false,
    note: 'the number is the K-sample importance-weighted bound, tighter than the ELBO of the same guide; the baseline of each draw is computed from the other draws, so there is nothing to learn and no bias; the signal is that of the whole joint, so the variance grows with the number of discrete elements (traceGraph credits each element with its own costs)',
    make: (c) => vimcoElbo({ ...particles(c), baseline: choiceOf(c, 'baseline', 'vimco') }),
  }),
  defineEstimator({
    name: 'relaxed',
    summary:
      'the pathwise ELBO of the Concrete (Gumbel-softmax) relaxation of the Bernoulli and one-hot guide sites, with an annealed temperature',
    factory: 'relaxedElbo',
    knobs: dict(temperatureKnobs),
    check: relaxableVerdict,
    bound: 'none',
    discrete: 'relaxed',
    reparameterised: false,
    note: 'the number is the ELBO of the relaxed model (the discrete prior replaced by the Concrete one at the temperature), a lower bound on the evidence of the relaxed model and not of the original one; it approaches the discrete ELBO as the temperature goes to zero, where the gradient is noisy. Valid only where the model reads each discrete value through a smooth function: a model that indexes by it or compares it is refused by the method',
    make: (c) => relaxedElbo(schedule(c)),
  }),
  defineEstimator({
    name: 'straightThrough',
    summary:
      'the ELBO with hard Bernoulli and one-hot draws forward and the gradient of the relaxed draw backward (straight-through)',
    factory: 'straightThroughElbo',
    knobs: dict(temperatureKnobs),
    check: relaxableVerdict,
    bound: 'lower',
    discrete: 'relaxed',
    reparameterised: false,
    note: 'the number is an estimate of the ELBO of the discrete guide (the draws are exactly hard and scored under the discrete densities), a lower bound on the log evidence; the gradient is biased, less so at a lower temperature; the model must accept one-hot values, and an index use is refused by the method',
    make: (c) => straightThroughElbo(schedule(c)),
  }),
]

/**
 * The guide entries for discrete latents, which `guides` appends to its own.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { discreteGuideEntries } from 'omai-engine/probprog/variational'
 * discreteGuideEntries.map((e) => e.name) // => ['autoDiscrete']
 * ```
 */
export const discreteGuideEntries: readonly GuideEntry[] = [
  defineGuide({
    name: 'autoDiscrete',
    summary:
      'a normal per continuous site and a categorical, Bernoulli or Poisson with learned logits or rate per element for each discrete site (mean field)',
    factory: 'autoDiscrete',
    params: 'discrete',
    knobs: dict({}),
    check: discreteGuideVerdict,
    bound: 'lower',
    discrete: 'score',
    reparameterised: false,
    groups: { discrete: 0 },
    needs: [],
    starts: [],
    note: 'the discrete draws have no reparameterised sampler: fit it with traceDiscrete (summed over the cells when they fit, else the score function), traceGraph, vimco, or the relaxed and straightThrough estimators; it covers every discrete latent, including those a model-side enumeration would sum out and those on an unbounded support',
    make: (m, _c, o) => autoDiscrete(m, o),
  }),
]
