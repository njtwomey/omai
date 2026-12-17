/**
 * Natural-gradient stochastic variational inference as methods, each with its own knobs and tape: `naturalGradientSviMethod`
 * fits a mean-field or full-rank Gaussian guide to any differentiable model by steps in the mean parameters, and
 * `conjugateNaturalSviMethod` runs minibatch conjugate updates in natural parameters on a conjugate-exponential model (batch
 * CAVI at rate one). One step per step, a state that serialises, `posterior(state)` the variational posterior of any step, the
 * natural gradient's length and the rate on the tape.
 */

import { foldIn, key as makeKey } from '../../../random/index.ts'
import { choice, dict, int, real } from '../../../space/index.ts'
import { primalOf, type Tensor, toFlat, type Value } from '../../../tensor/index.ts'
import type { Algorithm } from '../../../trace/index.ts'
import {
  type ChannelTable,
  type Config,
  type Contract,
  channelSources,
  defineContract,
  derived,
  Log,
  type ObservableMethod,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../../../trace/index.ts'
import {
  flag,
  guard,
  type MethodModel,
  type ModelAnalysis,
  num,
  pick,
  posteriorJson,
  programOf,
  restorable,
} from '../../inference/_support.ts'
import { defineInferenceMethod, type InferenceMethod, type SiteValues } from '../../inference/method.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import type { Model } from '../../primitives.ts'
import { sviFitSignals } from '../engines/svi.ts'
import {
  type ConjugateNaturalState,
  conjugateNaturalGradientAlgorithm,
  conjugateNaturalMarginals,
  type GaussianNaturalState,
  gaussianNaturalGradientAlgorithm,
} from '../engines/svi-natural.ts'
import { toRecord } from '../params/guide-params.ts'
import { latentsVerdict } from '../registry/checks.ts'
import { estimators } from '../registry/estimators.ts'
import { guides } from '../registry/guides.ts'
import { conjugateNaturalVerdict } from './svi-conjugate-verdict.ts'
import { diagnoseKnobs, variationalPosterior } from './variational-posterior.ts'

type Family = NonNullable<(typeof guides.entries)[number]['naturalFamily']>

// The Gaussian guides a natural-gradient step applies to, from the table: each names the family it is (`meanField`, `fullRank`).
const gaussians = guides.entries.filter((g) => g.naturalFamily !== undefined)
// The estimator whose gradient the natural-gradient steps are taken from: the plain ELBO's, in the mean parameters.
const NATURAL_ESTIMATOR = 'trace'

/**
 * What the natural-gradient method reads from the registry: the Gaussian guides that name a natural-gradient family, and the
 * estimator of its ELBO.
 *
 * @concept variational-inference
 */
export const naturalUse: { readonly guides: readonly string[]; readonly estimators: readonly string[] } = {
  guides: gaussians.map((g) => g.name),
  estimators: [NATURAL_ESTIMATOR],
}
const familyOf = (name: string): Family => guides.get(name).naturalFamily ?? 'meanField'

/** The paths the Gaussian natural-gradient method logs. */
export type NaturalPath =
  | 'svi/elbo'
  | 'svi/loss'
  | 'svi/smoothed'
  | 'svi/naturalGradNorm'
  | 'svi/rate'
  | `svi/params/${string}`
  | 'svi/snapshot'

const rateKnobs = (delay: number) => ({
  rate0: real(0.01, 1, {
    log: true,
    default: 1,
    label: 'first rate',
    description: 'the first step size (1: the CAVI step on a conjugate model)',
  }),
  delay: real(0, 1000, {
    default: delay,
    label: 'delay',
    description: 'added to the step before the power of the rate',
  }),
  forgetting: real(0, 1, {
    default: 0.7,
    label: 'forgetting',
    description: 'the exponent of the Robbins-Monro rate (0: constant)',
  }),
})

/** What natural-gradient SVI with a Gaussian guide can report. */
export interface NaturalChannels {
  readonly 'svi/elbo': RealSteps
  readonly 'svi/loss': RealSteps
  readonly 'svi/smoothed': RealSteps
  readonly 'svi/naturalGradNorm': RealSteps
  readonly 'svi/rate': RealSteps
  readonly 'svi/params/*': Stepped<readonly SiteValues[]>
}

const naturalChannels: ChannelTable<NaturalChannels> = {
  'svi/elbo': stepChannels.real('the estimated evidence lower bound', 'higher'),
  'svi/loss': stepChannels.real('minus the ELBO', 'lower'),
  'svi/smoothed': stepChannels.real('the ELBO as a moving average', 'higher'),
  'svi/naturalGradNorm': stepChannels.real(
    'the length of the natural gradient (the gradient in the mean parameters)',
    'lower',
  ),
  'svi/rate': stepChannels.real(
    'the step size the natural-gradient step was made with (0: the line search refused it)',
  ),
  'svi/params/*': stepChannel(
    'a guide parameter (location and scale or Cholesky factor), constrained scale',
    valueTypes.map(valueTypes.float64(['...'])),
  ),
}

/**
 * Natural-gradient SVI with a mean-field or full-rank Gaussian guide on the unconstrained scale: the step is the ordinary
 * gradient in the guide's mean parameters, with a Robbins-Monro rate (`rate0 (t + delay)^-forgetting`). On a conjugate Gaussian
 * model it reaches the posterior in a few steps where the plain gradient takes hundreds. Elsewhere a step of size one overshoots,
 * so each step is a line search on the sampled ELBO (`lineSearch`): made only if the ELBO on the same draws does not fall,
 * halved until it does, refused when no size does; the run ends `diverged` when the ELBO or the gradient is not finite, the
 * ELBO blows up or the estimator throws. Knobs: the family, the estimator's particles, the rate, the line search, the stopping
 * rule (`tol`, `patience`, `minSteps`, `window`). The tape adds `svi/naturalGradNorm` and `svi/rate`.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @returns The method.
 * @concept variational-inference
 * @index estimator Natural-gradient SVI with a mean-field or full-rank Gaussian guide.
 * @example
 * ```ts
 * import { naturalGradientSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { item } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const method = naturalGradientSviMethod(model)
 * const s = session(method, { steps: 60, mode: 'eager', config: { numParticles: 16 } })
 * Math.abs(item(method.posterior?.(s.state, s.config).mean('m') ?? 0) - 1) < 0.1 // => true
 * ```
 */
export function naturalGradientSviMethod(
  model: MethodModel,
  options: { readonly name?: string } = {},
): ObservableMethod<InferenceMethod<GaussianNaturalState, Config, NaturalPath, ModelAnalysis>, NaturalChannels> {
  const program = programOf(model)
  const name = options.name ?? 'svi-natural'
  const built = Object.fromEntries(gaussians.map((g) => [g.naturalFamily, g.make(program, {}, { initScale: 0.5 })]))
  const check = latentsVerdict
  const ensure = guard(name, model, check)
  // `guide` is the name of the choice; `family` is the older one and still works: a `family` other than its default wins.
  const familyIn = (config: Config): Family => {
    const family = pick(config, 'family') as Family
    return family !== 'meanField' ? family : familyOf(pick(config, 'guide'))
  }
  const posterior = (state: GaussianNaturalState, config: Config): Posterior =>
    variationalPosterior(built[familyIn(config)] as Model, toRecord(state.params), state.elbo, {
      program,
      bound: 'lower',
      signals: sviFitSignals(state),
      tol: num(config, 'tol'),
      ...(flag(config, 'diagnose') ? { diagnose: num(config, 'diagnoseDraws') } : {}),
    })
  const method = defineInferenceMethod<GaussianNaturalState, Config, NaturalChannels, NaturalPath, ModelAnalysis>(
    {
      name,
      family: 'variational',
      description: 'natural-gradient SVI with a mean-field or full-rank Gaussian guide',
      config: dict({
        guide: choice(
          gaussians.map((g) => g.name),
          {
            default: 'autoNormal',
            label: 'guide',
            description: 'a normal per site (autoNormal), or one over the whole latent vector (autoMultivariateNormal)',
          },
        ),
        family: choice(
          gaussians.map((g) => g.naturalFamily as Family),
          {
            default: 'meanField',
            label: 'guide (older name)',
            description:
              'the older name of the guide choice: meanField is autoNormal, fullRank is autoMultivariateNormal',
          },
        ),
        numParticles: int(1, 256, { default: 8, label: 'particles', description: 'draws of the guide per gradient' }),
        ...rateKnobs(5),
        tol: real(0, 1, {
          default: 0,
          label: 'tolerance',
          description:
            'stop when the moving average of the ELBO changes by less than this share between two checks, `patience` checks in a row (0: off)',
        }),
        patience: int(1, 1000, {
          default: 3,
          label: 'patience',
          description: 'quiet checks in a row that stop a run (read when the tolerance is above zero)',
        }),
        minSteps: int(0, 1_000_000, {
          default: 100,
          label: 'minimum steps',
          description: 'no stop by the tolerance before this many steps',
        }),
        window: int(2, 10_000, {
          default: 50,
          label: 'window',
          description:
            'the time scale in steps of the moving average the tolerance reads and the spacing of its checks',
        }),
        lineSearch: int(0, 30, {
          default: 8,
          label: 'line search',
          description:
            'the natural step is made only if the ELBO on the same draws does not fall; it is halved up to this many times until it does, and refused if it never does (0: the step as scheduled)',
        }),
        ...diagnoseKnobs,
      }),
      check,
      posterior,
      defaults: { 'svi/elbo': Log(), 'svi/naturalGradNorm': Log() },
      contract: (config): Contract<GaussianNaturalState, NaturalPath> =>
        defineContract({
          ...channelSources(naturalChannels, {
            'svi/elbo': { quantity: 'objective' },
            'svi/naturalGradNorm': { quantity: 'stationarity' },
            'svi/rate': { quantity: 'step' },
            'svi/params/*': { role: 'param' },
          }),
          'svi/snapshot': derived<GaussianNaturalState>({
            cost: 'dear',
            description: 'the variational posterior of the state as JSON',
            compute: (s) => posteriorJson(posterior(s, config)),
          }),
        }),
      make: (config, key) => {
        const inner = gaussianNaturalGradientAlgorithm(program, undefined, {
          family: familyIn(config),
          elbo: estimators.get(NATURAL_ESTIMATOR).make(config),
          rate0: num(config, 'rate0'),
          delay: num(config, 'delay'),
          forgetting: num(config, 'forgetting'),
          tol: num(config, 'tol'),
          ...(typeof config['patience'] === 'number' ? { patience: config['patience'] } : {}),
          ...(typeof config['minSteps'] === 'number' ? { minSteps: config['minSteps'] } : {}),
          ...(typeof config['window'] === 'number' ? { window: config['window'] } : {}),
          ...(typeof config['lineSearch'] === 'number' ? { lineSearch: config['lineSearch'] } : {}),
        })
        const alg = restorable(inner, foldIn(key, 0), {
          to: inner.codec.to,
          from: inner.codec.from,
        })
        return {
          ...alg,
          init: (k) => {
            ensure()
            return alg.init(k)
          },
          step: (s, ctx) => {
            const next = alg.step(s, ctx)
            if (Number.isFinite(next.elbo)) {
              ctx.log('svi/elbo', next.elbo)
              ctx.log('svi/loss', -next.elbo)
            }
            if (Number.isFinite(next.smoothed)) ctx.log('svi/smoothed', next.smoothed)
            if (Number.isFinite(next.naturalGradNorm)) ctx.log('svi/naturalGradNorm', next.naturalGradNorm)
            ctx.log('svi/rate', next.rate)
            for (const [k, value] of Object.entries(toRecord(next.params))) {
              const path = `svi/params/${k}` as const
              if (ctx.wants(path)) ctx.log(path, value)
            }
            return next
          },
        }
      },
    },
    naturalChannels,
  )
  return method
}

/** The paths the conjugate natural-gradient method logs. */
export type ConjugateNaturalPath = 'svi/elbo' | 'svi/naturalGradNorm' | 'svi/rate' | 'svi/snapshot'

/** What natural-gradient SVI on a conjugate model can report. */
export interface ConjugateNaturalChannels {
  readonly 'svi/elbo': RealSteps
  readonly 'svi/naturalGradNorm': RealSteps
  readonly 'svi/rate': RealSteps
}

const conjugateNaturalChannels: ChannelTable<ConjugateNaturalChannels> = {
  'svi/elbo': stepChannels.real('a Monte Carlo estimate of the evidence lower bound', 'higher'),
  'svi/naturalGradNorm': stepChannels.real(
    'the length of the natural gradient: the gap to the minibatch target',
    'lower',
  ),
  'svi/rate': stepChannels.real('the step size'),
}

/**
 * Natural-gradient SVI on a conjugate-exponential model: every latent node is a conjugate prior of its observations, the
 * guide is that prior's family in natural parameters, and a step moves them towards the prior plus the (rescaled) sufficient
 * statistics of a minibatch by a Robbins-Monro rate. With `batchSize` 0 (all the data) and the first rate of one, the first step
 * is batch CAVI, the exact posterior. Knobs: the minibatch, the rate schedule, the ELBO draws, the tolerance. The tape is the ELBO,
 * the natural gradient's length and the rate.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @returns The method; its `check` is `conjugateNaturalVerdict` (every latent node a conjugate prior, and where one is not, the sentence names it, what breaks it and what to run instead).
 * @concept variational-inference
 * @index estimator Natural-gradient SVI on conjugate models, minibatch CAVI with a Robbins-Monro rate.
 * @example
 * ```ts
 * import { conjugateNaturalSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { item } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const method = conjugateNaturalSviMethod(model)
 * const s = session(method, { steps: 1, mode: 'eager' })
 * item(method.posterior?.(s.state, s.config).mean('m') ?? 0) // => 1
 * ```
 */
export function conjugateNaturalSviMethod(
  model: MethodModel,
  options: { readonly name?: string } = {},
): ObservableMethod<
  InferenceMethod<ConjugateNaturalState, Config, ConjugateNaturalPath, ModelAnalysis>,
  ConjugateNaturalChannels
> {
  const program = programOf(model)
  const name = options.name ?? 'svi-conjugate-natural'
  const check = conjugateNaturalVerdict
  const ensure = guard(name, model, check)
  const posterior = (state: ConjugateNaturalState): Posterior => {
    const marginals = conjugateNaturalMarginals(program, undefined, state)
    return definePosterior({
      form: 'variational',
      engine: 'svi',
      sites: Object.keys(marginals),
      marginals,
      status: 'completed',
      diagnostics: { elbo: Number.isFinite(state.elbo) ? state.elbo : null, guide: 'conjugate natural parameters' },
      sampler: (key, n) =>
        Object.fromEntries(
          Object.entries(marginals).map(([site, d], i) => [site, primalOf(d.sample(foldIn(key, i), [n])) as Tensor]),
        ),
      logProb: (values) =>
        Object.entries(marginals).reduce(
          (acc, [site, d]) => acc + toFlat(primalOf(d.logProb(values[site] as Value))).reduce((a, b) => a + b, 0),
          0,
        ),
    })
  }
  const method = defineInferenceMethod<
    ConjugateNaturalState,
    Config,
    ConjugateNaturalChannels,
    ConjugateNaturalPath,
    ModelAnalysis
  >(
    {
      name,
      family: 'variational',
      description: 'natural-gradient SVI on a conjugate-exponential model: minibatch conjugate updates',
      config: dict({
        batchSize: int(0, 1_000_000, {
          default: 0,
          label: 'minibatch',
          description: 'observations per step (0: all, which is batch CAVI)',
        }),
        ...rateKnobs(1),
        elboDraws: int(1, 256, { default: 8, label: 'ELBO draws' }),
        tol: real(0, 100, {
          default: 0,
          label: 'tolerance',
          description: 'stop when the natural gradient is this short (0: off)',
        }),
      }),
      check,
      posterior,
      defaults: { 'svi/elbo': Log(), 'svi/naturalGradNorm': Log() },
      contract: (): Contract<ConjugateNaturalState, ConjugateNaturalPath> =>
        defineContract({
          ...channelSources(conjugateNaturalChannels, {
            'svi/elbo': { quantity: 'objective' },
            'svi/naturalGradNorm': { quantity: 'stationarity' },
            'svi/rate': { quantity: 'step' },
          }),
          'svi/snapshot': derived<ConjugateNaturalState>({
            cost: 'dear',
            description: 'the variational posterior of the state as JSON',
            compute: (s) => posteriorJson(posterior(s)),
          }),
        }),
      make: (config) => {
        const batch = num(config, 'batchSize')
        // The engine writes its own names beside the method’s paths: the method takes it with its names left open.
        const alg: Algorithm<ConjugateNaturalState> = restorable(
          conjugateNaturalGradientAlgorithm(program, undefined, {
            ...(batch > 0 ? { batchSize: batch } : {}),
            rate0: num(config, 'rate0'),
            delay: num(config, 'delay'),
            forgetting: num(config, 'forgetting'),
            elboDraws: num(config, 'elboDraws'),
            tol: num(config, 'tol'),
          }),
          foldIn(makeKey(0), 1),
        )
        return {
          ...alg,
          init: (k) => {
            ensure()
            return alg.init(k)
          },
          step: (s, ctx) => {
            const next = alg.step(s, ctx)
            if (Number.isFinite(next.elbo)) ctx.log('svi/elbo', next.elbo)
            if (Number.isFinite(next.naturalGradNorm)) ctx.log('svi/naturalGradNorm', next.naturalGradNorm)
            ctx.log('svi/rate', next.rate)
            return next
          },
        }
      },
    },
    conjugateNaturalChannels,
  )
  return method
}
