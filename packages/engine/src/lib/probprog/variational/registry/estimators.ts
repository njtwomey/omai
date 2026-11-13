/**
 * The `estimators` table: the eight ways the library forms a loss from a draw of the guide, one entry each, with what
 * the number it reports is (`bound`), how it treats discrete latents, whether it needs reparameterised guide sites, its
 * knobs and a verdict on a model. A method offers an estimator by the name of its entry; nothing else lists them. The
 * defaults of the knobs are those of the estimator's own factory, and a method that offers a knob with another default
 * (five particles for the doubly reparameterised gradient) refines the entry's knob rather than declaring it again.
 */

import { choice, dict, int, real } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import { type ModelAnalysis, no } from '../../inference/_support.ts'
import type { Verdict } from '../../inference/method.ts'
import { importanceWeightedElbo, renyiElbo, traceElbo, traceMeanFieldElbo } from '../estimators/elbo.ts'
import { traceEnumElbo } from '../estimators/elbo-enum.ts'
import { dregElbo, stlElbo } from '../estimators/elbo-extra.ts'
import { traceGraphElbo } from '../estimators/elbo-graph.ts'
import { discreteLatents, latentsVerdict } from './checks.ts'
import { defineEstimator, defineTable, type EstimatorEntry, type Table } from './define.ts'

const numberOf = (c: Config, name: string, fallback: number): number => {
  const v = c[name]
  return typeof v === 'number' ? v : fallback
}
const choiceOf = <T extends string>(c: Config, name: string, fallback: T): T => {
  const v = c[name]
  return typeof v === 'string' ? (v as T) : fallback
}
/** The particles of a configuration when it has a count, so an estimator keeps its own default when a method gives none. */
const particles = (c: Config): { readonly numParticles?: number } =>
  typeof c['numParticles'] === 'number' ? { numParticles: c['numParticles'] } : {}

const numParticles = (low: number, value: number): ReturnType<typeof int> =>
  int(low, 256, { default: value, label: 'particles' })

/** A verdict for an estimator that has no condition of its own: the latents the methods need. */
const anyModel = (a: ModelAnalysis): Verdict => latentsVerdict(a)

/** The table of ELBO estimators. */
const entries: readonly EstimatorEntry[] = [
  defineEstimator({
    name: 'trace',
    summary:
      'the ELBO by the pathwise gradient, with score-function terms and a moving-average baseline for guide sites that have no reparameterised sampler',
    factory: 'traceElbo',
    knobs: dict({ numParticles: numParticles(1, 1) }),
    check: anyModel,
    bound: 'lower',
    discrete: 'score',
    reparameterised: false,
    note: 'the finite discrete latents of the model are enumerated inside every particle; those of the guide get score-function terms',
    make: (c) => traceElbo(particles(c)),
  }),
  defineEstimator({
    name: 'traceMeanField',
    summary: 'the ELBO with the closed-form KL of each site where one exists (NumPyro `TraceMeanField_ELBO`)',
    factory: 'traceMeanFieldElbo',
    knobs: dict({ numParticles: numParticles(1, 1) }),
    check: (a) => {
      const base = latentsVerdict(a)
      const discrete = discreteLatents(a)
      if (!base.applies || discrete.length === 0) return base
      return no(
        `traceMeanFieldElbo does not sum over the discrete latents (${discrete.join(', ')}), so its objective is wrong on this model`,
        ['no finite discrete latents'],
        'use the traceEnum or the trace estimator',
      )
    },
    bound: 'lower',
    discrete: 'none',
    reparameterised: false,
    note: 'it traces the model without enumeration, so on a model with a discrete latent it is silently wrong (audit gap 2, wave 2b); the method kinds still accept that model, and their check does not consult this verdict yet',
    make: (c) => traceMeanFieldElbo(particles(c)),
  }),
  defineEstimator({
    name: 'importanceWeighted',
    summary: 'the importance-weighted bound (IWAE) with the pathwise gradient',
    factory: 'importanceWeightedElbo',
    knobs: dict({ numParticles: numParticles(1, 5) }),
    check: anyModel,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    note: 'its gradient is the plain pathwise one, which loses signal as particles grow; it over-disperses the fit (audit gap 10)',
    make: (c) => importanceWeightedElbo(particles(c)),
  }),
  defineEstimator({
    name: 'renyi',
    summary: 'the Renyi alpha-divergence bound with K particles (alpha 0 is the importance-weighted bound)',
    factory: 'renyiElbo',
    knobs: dict({
      alpha: real(-4, 0.99, {
        default: 0,
        label: 'alpha',
        description: '0: importance-weighted bound; towards 1: the ELBO; negative: mass-covering',
      }),
      numParticles: numParticles(2, 2),
    }),
    check: anyModel,
    bound: (c) => (numberOf(c, 'alpha', 0) < 0 ? 'upper' : 'lower'),
    discrete: 'none',
    reparameterised: true,
    note: 'for a negative alpha the bound lies above the log evidence, so it is declared `upper` there',
    make: (c) => renyiElbo({ alpha: numberOf(c, 'alpha', 0), ...particles(c) }),
  }),
  defineEstimator({
    name: 'traceGraph',
    summary:
      'the Rao-Blackwellised score-function ELBO: each score term keeps only the costs that depend on its site, with a control variate',
    factory: 'traceGraphElbo',
    knobs: dict({
      baseline: choice(['none', 'decay', 'leaveOneOut', 'learned'], {
        default: 'decay',
        label: 'baseline',
        description: 'the control variate of each score term',
      }),
      baselineDecay: real(0, 0.999, { default: 0.9, label: 'baseline decay' }),
      numParticles: numParticles(1, 1),
      scoreAll: choice(['no', 'yes'], { default: 'no', label: 'score every site' }),
    }),
    check: anyModel,
    bound: 'lower',
    discrete: 'score',
    reparameterised: false,
    make: (c) =>
      traceGraphElbo({
        baseline: choiceOf(c, 'baseline', 'decay'),
        baselineDecay: numberOf(c, 'baselineDecay', 0.9),
        ...particles(c),
        scoreAll: choiceOf<string>(c, 'scoreAll', 'no') === 'yes',
      }),
  }),
  defineEstimator({
    name: 'traceEnum',
    summary:
      'the ELBO with the discrete latents of the model summed out by plated contraction and those of the guide enumerated',
    factory: 'traceEnumElbo',
    knobs: dict({
      enumerateGuide: choice(['all', 'marked', 'none'], {
        default: 'all',
        label: 'enumerate guide sites',
        description: 'which finite discrete guide sites are enumerated',
      }),
      maxCells: int(1, 100_000, {
        default: 256,
        label: 'most joint states',
        description: 'per particle; more is refused',
      }),
      numParticles: numParticles(1, 1),
    }),
    check: anyModel,
    bound: 'lower',
    discrete: 'enumerate',
    reparameterised: false,
    note: 'each enumerated guide site is weighted by its probability and the cell is scored with the guide density the guide declares; the mixture guide declares the density of its mixture, so the objective is the ELBO of the mixture',
    make: (c) =>
      traceEnumElbo({
        guide: choiceOf(c, 'enumerateGuide', 'all'),
        maxCells: numberOf(c, 'maxCells', 256),
        ...particles(c),
      }),
  }),
  defineEstimator({
    name: 'stl',
    summary: 'sticking the landing: the pathwise gradient with the guide evaluated at stopped parameters',
    factory: 'stlElbo',
    knobs: dict({ numParticles: numParticles(1, 1) }),
    check: anyModel,
    bound: 'surrogate',
    discrete: 'none',
    reparameterised: true,
    note: 'the value it reports is the ELBO estimate; the loss is a surrogate whose gradient is the ELBO gradient without the score of the guide',
    make: (c) => stlElbo(particles(c)),
  }),
  defineEstimator({
    name: 'dreg',
    summary: 'the importance-weighted bound with the doubly reparameterised gradient',
    factory: 'dregElbo',
    knobs: dict({ numParticles: numParticles(1, 5) }),
    check: anyModel,
    bound: 'surrogate',
    discrete: 'none',
    reparameterised: true,
    note: 'the value it reports is the importance-weighted bound; the loss is a surrogate with the doubly reparameterised gradient',
    make: (c) => dregElbo(particles(c)),
  }),
]

/**
 * The ELBO estimators by name: `trace`, `traceMeanField`, `importanceWeighted`, `renyi`, `traceGraph`, `traceEnum`, `stl`
 * and `dreg`, each with its `bound`, `discrete` handling, `reparameterised` requirement, knobs and `check`. The variational
 * methods read their estimator from here, so adding an estimator is one `defineEstimator` entry.
 *
 * @concept variational-inference
 * @index table The ELBO estimators by name, with bound, discrete handling, knobs and checks.
 * @example
 * ```ts
 * import { estimators } from 'omai-engine/probprog/variational'
 * [estimators.names.length, estimators.get('dreg').bound, estimators.get('traceEnum').discrete] // => [8, 'surrogate', 'enumerate']
 * ```
 */
export const estimators: Table<EstimatorEntry> = defineTable('estimator', entries)
