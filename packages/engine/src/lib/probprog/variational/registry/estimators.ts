/**
 * The `estimators` table: the twelve ways the library forms a loss from a draw of the guide, one entry each, with what
 * the number it reports is (`bound`), how it treats discrete latents, whether it needs reparameterised guide sites, its
 * knobs and a verdict on a model. A method offers an estimator by the name of its entry; nothing else lists them. The
 * defaults of the knobs are those of the estimator's own factory, and a method that offers a knob with another default
 * (five particles for the doubly reparameterised gradient) refines the entry's knob rather than declaring it again.
 */

import { choice, dict, int, real } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { Verdict } from '../../inference/method.ts'
import { importanceWeightedElbo, renyiElbo, traceElbo, traceMeanFieldElbo } from '../estimators/elbo.ts'
import { traceEnumElbo } from '../estimators/elbo-enum.ts'
import { dregElbo, stlElbo } from '../estimators/elbo-extra.ts'
import { traceGraphElbo } from '../estimators/elbo-graph.ts'
import { latentsVerdict } from './checks.ts'
import { defineEstimator, defineTable, type EstimatorEntry, type Table } from './define.ts'
import { discreteEstimatorEntries } from './discrete-entries.ts'
import { divergenceEntries } from './estimators-divergence.ts'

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
    check: anyModel,
    bound: 'lower',
    discrete: 'enumerate',
    reparameterised: true,
    note: 'the discrete latents of the model are summed out as in trace and the continuous ones keep their closed-form KL; the gradient is pathwise only, so the guide sites must be reparameterised',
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
    note: 'the number is the K-sample bound, tighter than the ELBO of the same guide, so it is not the ELBO of the fitted guide; the guide that maximises it is wider than the ELBO optimum where the posterior is not Gaussian, and the pathwise gradient (its score part loses signal as K grows) widens the fit further, so use dreg for the tight gradient of the same bound (audit gap 10)',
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
    bound: (c) => (numberOf(c, 'alpha', 0) < 0 ? 'none' : 'lower'),
    discrete: 'none',
    reparameterised: true,
    note: 'the number is the K-sample Renyi estimate, which is tighter than the ELBO of the same guide for alpha at or below 0 and not the ELBO of the fitted guide; the loop maximises it for every alpha (as Li and Turner 2016 and NumPyro do). For a negative alpha the exact Renyi bound is an upper bound on the log evidence, but it is minimised by the posterior and it is the bias of the K-sample estimate (which lies below it, and below the log evidence at small K) that makes the maximum finite and near the posterior, so the number is not a bound there and is declared `none`; use cubo for an upper bound that the fit lowers',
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
    note: 'the number is the ELBO estimate; the surrogate adds baselined score-function terms for the guide sites without a reparameterised sampler, so svi/surrogate differs from minus svi/elbo then',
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
    note: 'the number is the ELBO estimate with the guide sites enumerated (each cell weighted by its probability and scored with the guide density the guide declares; the mixture guide declares that of its mixture, so the objective is the ELBO of the mixture); the surrogate adds score terms for any guide site left to sampling, so svi/surrogate differs from minus svi/elbo then',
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
    note: 'the number is the ELBO estimate; the loss is a surrogate whose gradient is the ELBO gradient without the score of the guide, and whose value is the same',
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
    note: 'the number is the K-sample importance-weighted bound (as importanceWeighted), the loss is a surrogate with the doubly reparameterised gradient: the tight gradient of that bound, without the score noise that widens the pathwise fit',
    make: (c) => dregElbo(particles(c)),
  }),
]

/**
 * The estimators by name: the ELBO's `trace`, `traceMeanField`, `importanceWeighted`, `renyi`, `traceGraph`, `traceEnum`, `stl`
 * and `dreg`, then the forward-KL family `forwardKl`, `cubo`, `fDivergence` and `tailAdaptive`, then `traceDiscrete`, `vimco`,
 * `relaxed` and `straightThrough` (the ones for discrete latents), each with its `bound`, `discrete` handling, `reparameterised`
 * requirement, knobs and `check`. The variational
 * methods read their estimator from here, so adding an estimator is one `defineEstimator` entry.
 *
 * @concept variational-inference
 * @index table The ELBO estimators by name, with bound, discrete handling, knobs and checks.
 * @example
 * ```ts
 * import { estimators } from 'omai-engine/probprog/variational'
 * [estimators.names.length, estimators.get('dreg').bound, estimators.get('traceEnum').discrete] // => [16, 'surrogate', 'enumerate']
 * ```
 */
export const estimators: Table<EstimatorEntry> = defineTable('estimator', [
  ...entries,
  ...divergenceEntries,
  ...discreteEstimatorEntries,
])
