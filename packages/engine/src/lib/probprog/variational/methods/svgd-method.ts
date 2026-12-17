/**
 * Stein variational gradient descent as an inference method on programs: one move of every particle per step, the mean log
 * density, the kernel's bandwidth and the largest move on the tape, a state that serialises (so a run resumes, seeks and
 * forks) and `posterior(state)` reading the particles, mapped back to the sites' supports, as equally weighted draws. It is a
 * method of the variational family with no density, so its `bound` is none: there is no ELBO and the posterior has no evidence.
 * The kernel, its bandwidth (the median heuristic or a number), the number of particles and the optimiser are knobs.
 */

import { optimisers, schedules } from '../../../optim/index.ts'
import { foldIn } from '../../../random/index.ts'
import { choice, completeOption, dict, int, real } from '../../../space/index.ts'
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
  stepChannels,
  type TensorSteps,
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
import { type SvgdKernel, type SvgdState, svgdPosterior, svgdProgramAlgorithm } from '../engines/svgd.ts'
import { latentsVerdict } from '../registry/checks.ts'
import { failedPosterior } from './variational-posterior.ts'

/** The paths the SVGD method logs. */
export type SvgdPath = 'svgd/logDensity' | 'svgd/bandwidth' | 'svgd/change' | 'svgd/particles' | 'svgd/snapshot'

/** What Stein variational gradient descent can report. */
export interface SvgdChannels {
  readonly 'svgd/logDensity': RealSteps
  readonly 'svgd/bandwidth': RealSteps
  readonly 'svgd/change': RealSteps
  readonly 'svgd/particles': TensorSteps
}

const svgdChannels: ChannelTable<SvgdChannels> = {
  'svgd/logDensity': stepChannels.real(
    'the mean log density of the particles on the unconstrained scale (not a bound on the evidence)',
    'higher',
  ),
  'svgd/bandwidth': stepChannels.real('the squared length scale of the kernel at the step'),
  'svgd/change': stepChannels.real('the largest move of a coordinate of any particle in the step', 'lower'),
  'svgd/particles': stepChannels.float64('the particles on the unconstrained scale, [n, D]', 'particles', 'dim'),
}

/**
 * Stein variational gradient descent (Liu and Wang 2016) on a program as a steppable, resumable method: particles in the
 * unconstrained space of the program's continuous latent sites, moved along the Stein direction (the RBF or rational quadratic
 * kernel of the library, bandwidth by the median heuristic) by the optimiser of the table. `posterior(state)` is the particles
 * as draws on the sites' supports; there is no bound (`svgd/logDensity` is the mean log density of the particles, which
 * the repulsion keeps below its maximum). With one particle the method is MAP in the unconstrained coordinates.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name.
 * @returns The method.
 * @concept stein-variational-gradient-descent
 * @index estimator Stein variational gradient descent on a program: particles, kernel, median heuristic, draws.
 * @example
 * ```ts
 * import { svgdMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * session(svgdMethod(model), { steps: 5, mode: 'eager', config: { particles: 8 } }).status // => 'completed'
 * ```
 */
export function svgdMethod(
  model: MethodModel,
  options: { readonly name?: string } = {},
): ObservableMethod<InferenceMethod<SvgdState, Config, SvgdPath, ModelAnalysis>, SvgdChannels> {
  const program = programOf(model)
  const name = options.name ?? 'svgd'
  const check = latentsVerdict
  const ensure = guard(name, model, check)
  const posterior = (state: SvgdState): Posterior => {
    if (state.steps === 0) return failedPosterior('svgd', 'no step has been taken yet')
    try {
      return svgdPosterior(
        program,
        state,
        Number.isFinite(state.change) && state.change < 1e-6 ? 'converged' : 'completed',
      )
    } catch (e) {
      return failedPosterior('svgd', e instanceof Error ? e.message : String(e))
    }
  }
  const method = defineInferenceMethod<SvgdState, Config, SvgdChannels, SvgdPath, ModelAnalysis>(
    {
      name,
      family: 'variational',
      description: 'Stein variational gradient descent: particles moved along the Stein direction of a kernel',
      config: dict({
        particles: int(1, 2000, { default: 50, label: 'particles', description: 'one particle is MAP' }),
        kernel: choice(['rbf', 'rationalQuadratic'], {
          default: 'rbf',
          label: 'kernel',
          description: 'the stationary kernel of the library whose Stein direction moves the particles',
        }),
        bandwidth: real(0, 1e6, {
          default: 0,
          label: 'bandwidth',
          description:
            'the squared length scale h of the RBF form exp(-d^2 / h); 0 takes the median heuristic every step',
        }),
        spread: real(0.01, 100, {
          default: 2,
          label: 'start spread',
          description: 'the particles start uniform on (-spread, spread) on the unconstrained scale',
        }),
        optimiser: { ...optimisers.space, default: 'adam' },
        schedule: { ...schedules.space, default: 'constant' },
        learningRate: real(1e-5, 10, { log: true, default: 0.1, label: 'learning rate' }),
        tol: real(0, 1, {
          default: 1e-8,
          label: 'tolerance',
          description: 'stop when no coordinate of any particle moves more than this',
        }),
      }),
      check,
      posterior,
      defaults: { 'svgd/logDensity': Log(), 'svgd/change': Log() },
      contract: (): Contract<SvgdState, SvgdPath> =>
        defineContract({
          ...channelSources(svgdChannels, {
            'svgd/change': { quantity: 'change' },
            'svgd/particles': { role: 'state' },
          }),
          'svgd/snapshot': derived<SvgdState>({
            cost: 'dear',
            description: 'the particles as a posterior as JSON: means, sds, quantiles',
            compute: (s) => posteriorJson(posterior(s)),
          }),
        }),
      make: (config, key) => {
        const bandwidth = num(config, 'bandwidth')
        const optimiser = optimisers.make(completeOption(optimisers, config['optimiser']))(
          schedules.make(completeOption(schedules, config['schedule']))(num(config, 'learningRate')),
        )
        // The engine writes its own names beside the method’s paths: the method takes it with its names left open.
        const alg: Algorithm<SvgdState> = restorable(
          svgdProgramAlgorithm(program, {
            particles: num(config, 'particles'),
            kernel: pick(config, 'kernel') as SvgdKernel,
            bandwidth: bandwidth > 0 ? bandwidth : 'median',
            optimiser,
            spread: num(config, 'spread'),
            tol: num(config, 'tol'),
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
            if (Number.isFinite(next.meanLogDensity)) ctx.log('svgd/logDensity', next.meanLogDensity)
            if (Number.isFinite(next.bandwidth)) ctx.log('svgd/bandwidth', next.bandwidth)
            if (Number.isFinite(next.change)) ctx.log('svgd/change', next.change)
            if (ctx.wants('svgd/particles')) ctx.log('svgd/particles', next.particles)
            return next
          },
        }
      },
    },
    svgdChannels,
  )
  return method
}
