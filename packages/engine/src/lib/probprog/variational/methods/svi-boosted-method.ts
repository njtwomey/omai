/**
 * Boosted variational inference as an inference method: one component of a growing mixture of Gaussians per step, each fitted by
 * the plain SVI loop to what the components so far leave unexplained (`engines/boosted.ts`), the ELBO of the mixture and the
 * newest weight on the tape, a state that serialises (so a run resumes, seeks and forks) and `posterior(state)` reading the
 * mixture so far through the `autoMixtureNormal` guide, which is what an anytime snapshot shows while the mixture grows.
 */

import { foldIn } from '../../../random/index.ts'
import { choice, dict, int, real } from '../../../space/index.ts'
import { toFlat } from '../../../tensor/index.ts'
import type { Algorithm } from '../../../trace/index.ts'
import {
  type ChannelTable,
  type Config,
  type Contract,
  type CountSteps,
  channelSources,
  defineContract,
  derived,
  Log,
  type ObservableMethod,
  type RealSteps,
  stepChannels,
} from '../../../trace/index.ts'
import {
  guard,
  type MethodModel,
  type ModelAnalysis,
  num,
  pick,
  posteriorJson,
  programOf,
  restorable,
} from '../../inference/_support.ts'
import { defineInferenceMethod, type InferenceMethod } from '../../inference/method.ts'
import type { Posterior } from '../../posterior.ts'
import { type BoostedState, type BoostStepSchedule, boostedAlgorithm, boostedParams } from '../engines/boosted.ts'
import { autoMixtureNormal } from '../guides/guides-mixture.ts'
import { latentsVerdict } from '../registry/checks.ts'
import { failedPosterior, variationalPosterior } from './variational-posterior.ts'

/** The paths the boosted method logs. */
export type BoostedPath = 'boost/elbo' | 'boost/weight' | 'boost/components' | 'boost/snapshot'

/** What boosted variational inference can report. */
export interface BoostedChannels {
  readonly 'boost/elbo': RealSteps
  readonly 'boost/weight': RealSteps
  readonly 'boost/components': CountSteps
}

const boostedChannels: ChannelTable<BoostedChannels> = {
  'boost/elbo': stepChannels.real(
    'the ELBO of the mixture of the components so far, a lower bound on the log evidence, estimated at fresh draws of the mixture',
    'higher',
  ),
  'boost/weight': stepChannels.real('the weight of the newest component in the mixture'),
  'boost/components': stepChannels.integer('the components so far'),
}

/**
 * Boosted variational inference (Guo et al. 2016; Miller, Foti and Adams 2016; Locatello et al. 2018) as a steppable, resumable
 * method: a mixture of Gaussians over the unconstrained latent vector grown one component per step. Each step fits the next
 * component, and with the `learned` schedule its weight, by `inner` steps of the plain SVI loop on the ELBO of the grown mixture
 * (the components so far held fixed and summed out exactly), starting where the mixture so far leaves the most unexplained; the
 * `frankWolfe` schedule fixes the weight at 2 / (t + 2) and `constant` at `weight`. The ELBO of the mixture after each component
 * is estimated at fresh draws and logged as `boost/elbo`; it rises with the components wherever the target has more than the
 * mixture holds, and is a lower bound on the log evidence at every one.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name.
 * @returns The method; the session's `steps` is the number of components at most (`components` stops it).
 * @concept variational-inference
 * @index estimator Boosted variational inference: a mixture of Gaussians grown one fitted component at a time.
 * @example
 * ```ts
 * import { boostedSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(boostedSviMethod(model), { steps: 2, mode: 'eager', config: { inner: 20 } }).status // => 'completed'
 * ```
 */
export function boostedSviMethod(
  model: MethodModel,
  options: { readonly name?: string } = {},
): ObservableMethod<InferenceMethod<BoostedState, Config, BoostedPath, ModelAnalysis>, BoostedChannels> {
  const program = programOf(model)
  const name = options.name ?? 'svi-boosted'
  const check = latentsVerdict
  const ensure = guard(name, model, check)
  const posterior = (state: BoostedState, config?: Config): Posterior => {
    const target = config === undefined ? state.components : num(config, 'components')
    if (state.components === 0 || state.elbos === null)
      return failedPosterior('svi', 'no component has been fitted yet')
    const elbo = state.stageElbo
    const final = toFlat(state.elbos)[state.components - 1] ?? Number.NaN
    return variationalPosterior(
      autoMixtureNormal(program, { components: state.components }),
      boostedParams(state),
      Number.isFinite(elbo) ? elbo : final,
      {
        program,
        bound: 'lower',
        signals: {
          params: {},
          elbo: final,
          smoothed: final,
          previous: final,
          status: state.components >= target ? 'converged' : 'budget',
          reason: `${state.components} of ${target} components`,
          finalElbo: final,
        },
      },
    )
  }
  const method = defineInferenceMethod<BoostedState, Config, BoostedChannels, BoostedPath, ModelAnalysis>(
    {
      name,
      family: 'variational',
      description: 'boosted variational inference: a mixture of Gaussians grown one fitted component at a time',
      config: dict({
        components: int(1, 32, { default: 3, label: 'components', description: 'Gaussians in the mixture at the end' }),
        stepSchedule: choice(['learned', 'frankWolfe', 'constant'], {
          default: 'learned',
          label: 'weight of a new component',
          description:
            'learned with the component by the loop, the Frank-Wolfe step 2 / (t + 2) for the t-th component counted from zero, or the constant `weight`',
        }),
        weight: real(0.01, 0.99, {
          default: 0.5,
          label: 'constant weight',
          description: 'the weight of every component after the first under the constant schedule',
        }),
        inner: int(1, 1_000_000, {
          default: 400,
          label: 'inner steps',
          description: 'steps of the SVI loop per component',
        }),
        numParticles: int(1, 256, {
          default: 2,
          label: 'particles',
          description: 'draws of the guide per ELBO estimate',
        }),
        learningRate: real(1e-5, 1, { log: true, default: 0.05, label: 'learning rate' }),
        candidates: int(3, 4096, {
          default: 64,
          label: 'start candidates',
          description: 'points among which a new component starts, by what the mixture so far leaves unexplained',
        }),
        elboDraws: int(2, 100_000, {
          default: 400,
          label: 'ELBO draws',
          description: 'draws of the guide that estimate the ELBO of the mixture after each component',
        }),
      }),
      check,
      posterior,
      defaults: { 'boost/elbo': Log(), 'boost/weight': Log() },
      contract: (): Contract<BoostedState, BoostedPath> =>
        defineContract({
          ...channelSources(boostedChannels, { 'boost/elbo': { quantity: 'objective' } }),
          'boost/snapshot': derived<BoostedState>({
            cost: 'dear',
            description: 'the mixture so far as JSON: means, sds, quantiles',
            compute: (s) => posteriorJson(posterior(s)),
          }),
        }),
      make: (config, key) => {
        // The engine writes its own names beside the method’s paths: the method takes it with its names left open.
        const alg: Algorithm<BoostedState> = restorable(
          boostedAlgorithm(program, {
            components: num(config, 'components'),
            stepSchedule: pick(config, 'stepSchedule') as BoostStepSchedule,
            weight: num(config, 'weight'),
            inner: num(config, 'inner'),
            numParticles: num(config, 'numParticles'),
            learningRate: num(config, 'learningRate'),
            candidates: num(config, 'candidates'),
            elboDraws: num(config, 'elboDraws'),
          }),
          foldIn(key, 0),
        )
        return {
          ...alg,
          init: (k) => {
            ensure()
            return alg.init(k)
          },
          step: (s, ctx) => {
            const next = alg.step(s, ctx)
            if (next.elbos !== null && next.failure === null) {
              ctx.log('boost/elbo', toFlat(next.elbos)[next.components - 1] ?? Number.NaN)
              ctx.log('boost/weight', next.weight)
              ctx.log('boost/components', next.components)
            }
            return next
          },
        }
      },
    },
    boostedChannels,
  )
  return method
}
