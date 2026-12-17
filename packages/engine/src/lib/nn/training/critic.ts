/**
 * Fitting a critic alone: the discriminator of a GAN trained against a fixed set of generated samples, the generator
 * frozen. `criticAlgorithm` is that single-player alternating run, with the critic's estimate E f(real) - E f(fake)
 * over the whole samples and the mean slope of the critic at the generated samples on the tape; `fitCritic` runs it and
 * returns the fitted critic with the estimate's trace. With the Wasserstein objective and a gradient penalty or
 * spectral normalisation the estimate approaches the Wasserstein-1 distance of the two samples, which `optim.emd`
 * gives exactly.
 */

import { grad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { discriminatorLoss, type GanObjective, gradientPenalty } from '../../losses/index.ts'
import { adam, type GradientTransformation } from '../../optim/index.ts'
import { foldIn, type Key, key as makeKey, randint } from '../../random/index.ts'
import {
  add,
  asTensor,
  item,
  mean,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  type Value,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  defineContract,
  metricSeries,
  type RealSteps,
  recorder,
  runAlgorithm,
  scalar,
  stepChannels,
  type TraceSchema,
  withContract,
} from '../../trace/index.ts'
import type { Module, Params } from '../module/module.ts'
import { type AlternatingPath, type AlternatingState, alternatingAlgorithm } from './alternating.ts'

/** The paths a critic fit logs besides the player's own. */
export type CriticPath = AlternatingPath<'critic'> | 'critic/estimate' | 'critic/slope'

/** What a critic fit logs. */
export const criticContract: Contract<AlternatingState, CriticPath> = defineContract({
  'player/critic/loss': scalar({
    description: 'the critic’s loss at its last update, penalty included',
    direction: 'lower',
    quantity: 'objective',
  }),
  'player/critic/gradNorm': scalar({
    description: 'the norm of the critic’s gradient',
    direction: 'lower',
    quantity: 'stationarity',
  }),
  'schedule/round': scalar({ description: 'updates taken' }),
  'critic/estimate': scalar({ description: 'the critic’s estimate E f(real) - E f(fake) on the whole samples' }),
  'critic/slope': scalar({ description: 'the mean norm of the critic’s input gradient at the generated samples' }),
})

/** Options of {@link criticAlgorithm} and {@link fitCritic}. */
export interface CriticOptions {
  /** The number of updates. */
  readonly steps: number
  /** Default Wasserstein. */
  readonly objective?: GanObjective
  /** Weight of the WGAN-GP gradient penalty (default 10 for Wasserstein, else 0). */
  readonly gradientPenalty?: number
  /** Default Adam (2e-3, b1 0, b2 0.9) as in WGAN-GP. */
  readonly optimizer?: GradientTransformation
  /** Samples of each set per update (default 64, or all of the smaller set). */
  readonly batchSize?: number
  /** Log the estimate and the slope every this many updates (default a fiftieth of the steps). */
  readonly every?: number
  /** The run's key (fitCritic only; default key 0). */
  readonly key?: Key
}

const scores = (critic: Module<Value, Value>, state: AlternatingState, x: Value): Value =>
  reshape(
    critic.apply(state.params['critic'] as Params, x, { train: false, buffers: state.buffers['critic'] ?? {} }),
    [-1],
  )

/** What {@link criticAlgorithm} writes. */
export interface CriticChannels {
  readonly 'player/critic/loss': RealSteps
  readonly 'player/critic/gradNorm': RealSteps
  readonly 'critic.loss': RealSteps
  readonly 'schedule/round': RealSteps
  readonly 'critic/estimate': RealSteps
  readonly 'critic/slope': RealSteps
}

/**
 * The channels of {@link criticAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { criticChannels } from 'omai-engine/nn/training'
 * Object.keys(criticChannels).length // => 6
 * ```
 */
export const criticChannels: ChannelTable<CriticChannels> = {
  'player/critic/loss': stepChannels.real(criticContract['player/critic/loss'].description, 'lower'),
  'player/critic/gradNorm': stepChannels.real(criticContract['player/critic/gradNorm'].description, 'lower'),
  'critic.loss': stepChannels.real('the loss of player critic, as the run observes it', 'lower'),
  'schedule/round': stepChannels.real(criticContract['schedule/round'].description),
  'critic/estimate': stepChannels.real(criticContract['critic/estimate'].description),
  'critic/slope': stepChannels.real(criticContract['critic/slope'].description),
}

/**
 * The critic fit as an alternating run with one player: each update draws `batchSize` real and `batchSize` generated
 * samples, takes the objective's discriminator loss and, if asked, the gradient penalty at their interpolates, and
 * steps the critic. Logs the loss and gradient norm of the update, and every `every` updates the estimate
 * E f(real) - E f(fake) over the whole samples and the mean norm of the critic's gradient at the generated ones.
 *
 * @param critic - The critic module (wrap its layers in `SpectralNorm` for the spectrally normalised critic).
 * @param real - Real samples `[n, ...]`.
 * @param fake - Generated samples `[m, ...]`, fixed.
 * @param options - Steps, objective, penalty, optimiser and logging interval.
 * @returns The algorithm; one step is one update.
 * @throws OmaiError with code `value` when `steps` is not a positive integer.
 * @concept generative-adversarial-networks
 * @index algorithm A critic fitted alone against fixed generated samples, with its estimate.
 * @example
 * ```ts
 * import { criticAlgorithm, mlp } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { tensor } from 'omai-engine/tensor'
 * criticAlgorithm(mlp([1, 4, 1], { key: key(0) }), tensor([[1], [2]]), tensor([[-1], [0]]), { steps: 3 }).name // => 'critic'
 * ```
 */
export function criticAlgorithm(
  critic: Module<Value, Value>,
  real: TensorLike,
  fake: TensorLike,
  options: CriticOptions,
): Algorithm<AlternatingState, keyof CriticChannels> {
  if (!Number.isInteger(options.steps) || options.steps < 1)
    throw new OmaiError('value', `criticAlgorithm: steps must be a positive integer, got ${options.steps}`)
  const realX = asTensor(real as never) as Tensor
  const fakeX = asTensor(fake as never) as Tensor
  const [nReal, nFake] = [realX.shape[0] ?? 0, fakeX.shape[0] ?? 0]
  const objective = options.objective ?? 'wasserstein'
  const penalty = options.gradientPenalty ?? (objective === 'wasserstein' ? 10 : 0)
  const batch = Math.max(1, Math.min(options.batchSize ?? 64, nReal, nFake))
  const every = Math.max(1, Math.round(options.every ?? options.steps / 50))
  const alg = alternatingAlgorithm<
    { real: Value; fake: Value; key: Key },
    'critic',
    'critic/estimate' | 'critic/slope'
  >({
    name: 'critic',
    players: [
      {
        name: 'critic',
        module: critic,
        optimizer: options.optimizer ?? adam({ learningRate: 2e-3, b1: 0, b2: 0.9 }),
        loss: (own, _all, b, scope) => {
          const f = (x: Value): Value => reshape(scope.apply('critic', own, x), [-1])
          const adv = discriminatorLoss(f(b.real), f(b.fake), { objective })
          return penalty > 0 ? add(adv, gradientPenalty(f, b.real, b.fake, { weight: penalty, key: b.key })) : adv
        },
      },
    ],
    batch: (k) => ({
      real: take(realX, randint(foldIn(k, 0), [batch], 0, nReal), 0),
      fake: take(fakeX, randint(foldIn(k, 1), [batch], 0, nFake), 0),
      key: foldIn(k, 2),
    }),
    rounds: options.steps,
    extra: (s, ctx) => {
      if (s.round % every !== 0 && s.round !== options.steps) return
      ctx.log('critic/estimate', item(sub(mean(scores(critic, s, realX)), mean(scores(critic, s, fakeX)))))
      if (!ctx.wants('critic/slope')) return
      const g = grad((x: Value) => sum(scores(critic, s, x)))(fakeX) as Value
      ctx.log('critic/slope', item(mean(sqrt(sum(square(reshape(g, [nFake, -1])), 1)))))
    },
  })
  return { ...alg, schema: withContract(alg.schema as TraceSchema, criticContract) }
}

/** A fitted critic and the trace of its estimate. */
export interface CriticFit {
  /** The fitted critic's parameters. */
  readonly params: Params
  /** Its buffers. */
  readonly buffers: Params
  /** The fitted critic: samples `[n, ...]` to scores `[n]`. */
  readonly score: (x: TensorLike) => Value
  /** The steps of the tape (numbered from 0) at which the estimate was taken: step 4 is after the fifth update. */
  readonly at: readonly number[]
  /** The estimate E f(real) - E f(fake) over the whole samples after each of those updates. */
  readonly estimate: readonly number[]
  /** The mean norm of the critic's gradient at the generated samples after each of those updates. */
  readonly slope: readonly number[]
  /** The critic's loss at every update. */
  readonly losses: readonly number[]
}

/**
 * Fit a critic to separate real from generated samples with the generator frozen (a GAN round of the discriminator
 * only), by {@link criticAlgorithm}, and return the critic with the trace of its estimate. With the Wasserstein
 * objective the estimate approaches the Wasserstein-1 distance between the two samples from below when the critic is
 * 1-Lipschitz (spectral normalisation) and slightly above it when it is only penalised towards slope 1.
 *
 * @param critic - The critic module.
 * @param real - Real samples `[n, ...]`.
 * @param fake - Generated samples `[m, ...]`.
 * @param options - Steps, objective, penalty, optimiser, logging interval and key.
 * @returns The fitted critic and its estimate, slope and loss traces.
 * @throws OmaiError with code `value` when `steps` is not a positive integer.
 * @concept generative-adversarial-networks
 * @index function Fit a critic alone to real and generated samples; returns critic and estimate trace.
 * @example
 * ```ts
 * import { fitCritic, Linear } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { tensor } from 'omai-engine/tensor'
 * const fit = fitCritic(new Linear(1, 1, { key: key(0) }), tensor([[1], [1]]), tensor([[-1], [-1]]), { steps: 5 })
 * fit.at.length // => 5
 * ```
 */
export function fitCritic(
  critic: Module<Value, Value>,
  real: TensorLike,
  fake: TensorLike,
  options: CriticOptions,
): CriticFit {
  const alg = criticAlgorithm(critic, real, fake, {
    ...options,
    every: options.every ?? Math.max(1, Math.round(options.steps / 50)),
  })
  const rec = recorder()
  const { state } = runAlgorithm(alg, { maxSteps: options.steps, key: options.key ?? makeKey(0), tracer: rec })
  const estimate = metricSeries(rec.run(), 'critic/estimate')
  const params = state.params['critic'] as Params
  const buffers = state.buffers['critic'] ?? {}
  return {
    params,
    buffers,
    score: (x) => reshape(critic.apply(params, asTensor(x as never) as Value, { train: false, buffers }), [-1]),
    at: estimate.steps,
    estimate: estimate.values,
    slope: metricSeries(rec.run(), 'critic/slope').values,
    losses: metricSeries(rec.run(), 'player/critic/loss').values,
  }
}
