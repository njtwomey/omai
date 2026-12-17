/**
 * Deterministic ADVI as an inference method (`svi-deterministic`): the sample-average ELBO of a Gaussian guide (mean-field or full-rank, the
 * guides of the registry that name a natural-gradient family) with its S base draws fixed once, maximised by L-BFGS, one iteration per step,
 * then one step that makes the fit record (the objective, its standard error and the finite-S bias from fresh draws) and, on request, the
 * linear-response covariance. The state serialises, so a run resumes and forks. It is a method of its own, like `laplace` and `pathfinder`,
 * because its optimiser is a line-search method of the whole objective and not a stochastic step; it shares the `svi/` paths of the other
 * kinds for what they have in common (the ELBO, its negative, the gradient norm, the parameters, the snapshot) and keeps the rest under
 * `dadvi/`.
 */

import type { Json } from '../../../base/index.ts'
import { infNorm, type LbfgsState, lbfgsAlgorithm } from '../../../optim/index.ts'
import { foldIn, key as makeKey } from '../../../random/index.ts'
import { choice, type DictSpace, dict, int, real } from '../../../space/index.ts'
import { fromStorage, sliceAxis, type Tensor, type Value, zeros } from '../../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Config,
  type Contract,
  type CountSteps,
  channelSources,
  defineContract,
  derived,
  Log,
  type ObservableMethod,
  onlyWhen,
  type RealSteps,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  toleranceStop,
  valueTypes,
} from '../../../trace/index.ts'
import {
  findInitialParams,
  type InitStrategy,
  initToMean,
  initToMedian,
  initToSample,
  initToUniform,
  potentialEnergy,
  type UnconstrainedModel,
} from '../../density.ts'
import {
  guard,
  type MethodModel,
  type ModelAnalysis,
  num,
  pick,
  posteriorJson,
  programOf,
} from '../../inference/_support.ts'
import { defineInferenceMethod, type InferenceMethod, type SiteValues } from '../../inference/method.ts'
import type { Posterior } from '../../posterior.ts'
import {
  baseDraws,
  type DadviFit,
  type DadviProblem,
  dadviFit,
  dadviPosterior,
  dadviProblem,
} from '../engines/dadvi.ts'
import { type LinearResponse, linearResponseOf } from '../engines/linear-response.ts'
import { latentsVerdict } from '../registry/checks.ts'
import { guides } from '../registry/guides.ts'
import { failedPosterior } from './variational-posterior.ts'

/** The initialisation strategy the `init` knob names. */
const startFor = (name: string): InitStrategy =>
  name === 'mean'
    ? initToMean()
    : name === 'sample'
      ? initToSample()
      : name === 'uniform'
        ? initToUniform()
        : initToMedian()

const gaussians = guides.entries.filter((g) => g.naturalFamily !== undefined)

/**
 * What the deterministic method reads from the registry: the Gaussian guides that name a family, and no estimator of the tables (its
 * objective is the sample average over fixed draws of the Gaussian family itself).
 *
 * @concept variational-inference
 */
export const deterministicUse: { readonly guides: readonly string[]; readonly estimators: readonly string[] } = {
  guides: gaussians.map((g) => g.name),
  estimators: [],
}

/** The paths the deterministic method logs. */
export type DeterministicPath =
  | 'svi/elbo'
  | 'svi/loss'
  | 'svi/gradNorm'
  | `svi/params/${string}`
  | 'svi/snapshot'
  | 'dadvi/stage'
  | 'dadvi/iteration'
  | 'dadvi/standardError'
  | 'dadvi/freshElbo'
  | 'dadvi/bias'
  | 'dadvi/linearResponse'

/** The state of {@link deterministicSviMethod}. */
export interface DeterministicState {
  /** `init` (a starting point and the draws), `optimise` (L-BFGS iterations), `finish` (the fit record, the check on fresh draws and the correction), `done`. */
  readonly stage: 'init' | 'optimise' | 'finish' | 'done'
  readonly opt: LbfgsState | null
  readonly iteration: number
  readonly fit: DadviFit | null
  readonly response: LinearResponse | null
  readonly failure: string | null
}

/** The knobs of {@link deterministicSviMethod} (the budget and snapshot knobs are added to them). */
export const deterministicKnobs: DictSpace = dict({
  guide: choice(
    gaussians.map((g) => g.name),
    { default: 'autoNormal', label: 'guide', description: 'the Gaussian family: mean-field or full-rank' },
  ),
  draws: int(2, 100_000, {
    default: 30,
    label: 'draws S',
    description: 'the base draws held fixed: the sample-average objective has a finite-S bias that shrinks as S grows',
  }),
  matchMoments: choice(['no', 'yes'], {
    default: 'no',
    label: 'match moments',
    description:
      'centre and whiten the base draws so their mean is 0 and their covariance the identity (needs S above the dimension)',
  }),
  seed: int(0, 2_147_483_647, {
    default: 0,
    label: 'seed of the draws',
    description: 'the key of the base draws: the same seed is the same objective',
  }),
  optimiser: choice(['lbfgs'], {
    default: 'lbfgs',
    label: 'optimiser',
    description: 'a quasi-Newton method on the whole objective',
  }),
  maxIterations: int(1, 1_000_000, { default: 500, label: 'iteration cap', description: 'L-BFGS iterations at most' }),
  gradTol: real(1e-14, 1e-2, {
    log: true,
    default: 1e-8,
    label: 'gradient tolerance',
    description: 'stop at this infinity norm of the gradient',
  }),
  initScale: real(1e-4, 10, {
    log: true,
    default: 0.1,
    label: 'initial scale',
    description: 'the starting standard deviation of the Gaussian',
  }),
  init: choice(['median', 'mean', 'sample', 'uniform'], { default: 'median', label: 'starting point' }),
  checkDraws: int(0, 1_000_000, {
    default: 200,
    label: 'check draws',
    description: 'fresh draws that estimate the finite-S bias and an unbiased ELBO at the solution (0: none)',
  }),
  linearResponse: choice(['no', 'yes'], {
    default: 'no',
    label: 'linear response',
    description:
      'correct the covariance by the Hessian of the objective at the solution (the posterior then carries it)',
  }),
})

/** The part of the report of deterministic ADVI that every variational method has. */
export interface GaussianFitChannels {
  readonly 'svi/elbo': RealSteps
  readonly 'svi/loss': RealSteps
  readonly 'svi/gradNorm': RealSteps
  readonly 'svi/params/*': Stepped<readonly SiteValues[]>
}

const fitChannels: ChannelTable<GaussianFitChannels> = {
  'svi/elbo': stepChannels.real(
    'the sample-average ELBO of the Gaussian on the S fixed draws at the iterate: not a bound (the fit maximises it on its own draws, so it exceeds the ELBO of the same Gaussian on fresh draws by about dadvi/bias)',
    'higher',
  ),
  'svi/loss': stepChannels.real('minus svi/elbo, the number L-BFGS lowers', 'lower'),
  'svi/gradNorm': stepChannels.real('the infinity norm of the gradient of the objective at the iterate', 'lower'),
  'svi/params/*': stepChannel(
    'the mean of the Gaussian on the unconstrained scale at the iterate',
    valueTypes.map(valueTypes.float64(['...'])),
  ),
}

/** What deterministic ADVI reports of its own optimiser and of the fit record. */
export interface DadviChannels {
  readonly 'dadvi/stage': CountSteps
  readonly 'dadvi/iteration': CountSteps
  readonly 'dadvi/standardError': RealSteps
  readonly 'dadvi/freshElbo': RealSteps
  readonly 'dadvi/bias': RealSteps
  readonly 'dadvi/linearResponse': RealSteps
}

const dadviChannels: ChannelTable<DadviChannels> = {
  'dadvi/stage': stepChannels.integer('1 while optimising, 2 at the fit record'),
  'dadvi/iteration': stepChannels.integer('L-BFGS iterations done'),
  'dadvi/standardError': stepChannels.real(
    'the standard error of the objective at the solution, sd / sqrt(S) of the S terms',
  ),
  'dadvi/freshElbo': onlyWhen(
    'a finite fresh-draw estimate at the fit record',
    stepChannels.real(
      'the ELBO of the fitted Gaussian on fresh draws: unbiased, a lower bound on the log evidence in expectation',
    ),
  ),
  'dadvi/bias': onlyWhen(
    'a finite fresh-draw estimate at the fit record',
    stepChannels.real(
      'the finite-S optimism of the objective: the sample-average ELBO minus the fresh-draw ELBO at the solution',
    ),
  ),
  'dadvi/linearResponse': onlyWhen(
    'linearResponse: yes',
    stepChannels.real(
      'the largest change of a standard deviation by the linear-response correction, |sd / sd of the Gaussian - 1|',
    ),
  ),
}

/** What deterministic ADVI can report. */
export interface DeterministicChannels extends GaussianFitChannels, DadviChannels {}

const deterministicChannels: ChannelTable<DeterministicChannels> = { ...fitChannels, ...dadviChannels }

/**
 * Deterministic ADVI on a model as a method with a fine step: L-BFGS on the sample-average ELBO of a mean-field or full-rank Gaussian
 * guide, one iteration per step, then one step that makes the fit record: the objective at the solution, its standard error, the ELBO on
 * fresh draws and the finite-S bias (how much the fixed draws flatter their own optimum), and, with `linearResponse`, the covariance
 * corrected by the Hessian. `svi/elbo` is the sample-average ELBO on the S fixed draws, which the fit maximises and which is therefore
 * optimistic: it is not a bound, and `dadvi/bias` says by how much it exceeds the ELBO of the same Gaussian on fresh draws. The run ends
 * `converged` when L-BFGS meets its gradient tolerance and `completed` at the iteration cap.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param options - A name.
 * @returns The method, with `check` (a likelihood and continuous latent sites) and `posterior`.
 * @concept variational-inference
 * @reference R. Giordano, M. Ingram and T. Broderick, Black box variational inference with a deterministic objective: faster, more accurate, and even more black box (JMLR 25, 2024, arXiv:2304.05527).
 * @index estimator Deterministic ADVI: fixed-draw sample-average ELBO of a Gaussian guide, L-BFGS, bias and standard error, linear response.
 * @example
 * ```ts
 * import { deterministicSviMethod } from 'omai-engine/probprog/inference'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { item } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const method = deterministicSviMethod(model)
 * const s = session(method, { steps: 200, mode: 'eager', config: { draws: 60, matchMoments: 'yes' } })
 * Math.abs(item(method.posterior?.(s.state, s.config).mean('m') ?? 0) - 1) < 1e-6 // => true
 * ```
 */
export function deterministicSviMethod(
  model: MethodModel,
  options: { readonly name?: string } = {},
): ObservableMethod<
  InferenceMethod<DeterministicState, Config, DeterministicPath, ModelAnalysis>,
  DeterministicChannels
> {
  const program = programOf(model)
  let umCache: UnconstrainedModel | undefined
  const unconstrained = (): UnconstrainedModel => {
    umCache ??= potentialEnergy(program, undefined)
    return umCache
  }
  const problems = new Map<string, DadviProblem>()
  /** The problem of a configuration: the base draws come from the `seed` knob, so a resumed or forked run builds the same objective. */
  const problemOf = (config: Config): DadviProblem => {
    const id = JSON.stringify([
      pick(config, 'guide'),
      num(config, 'draws'),
      pick(config, 'matchMoments'),
      num(config, 'seed'),
    ])
    let p = problems.get(id)
    if (p === undefined) {
      p = dadviProblem(unconstrained(), {
        family: guides.get(pick(config, 'guide')).naturalFamily ?? 'meanField',
        eps: baseDraws(
          makeKey(num(config, 'seed')),
          num(config, 'draws'),
          unconstrained().dim,
          pick(config, 'matchMoments') === 'yes',
        ),
      })
      problems.set(id, p)
    }
    return p
  }
  const check = (a: ModelAnalysis) => latentsVerdict(a)
  const ensure = guard(options.name ?? 'svi-deterministic', model, check)
  const posterior = (state: DeterministicState, config: Config): Posterior => {
    if (state.failure !== null) return failedPosterior('dadvi', state.failure)
    const um = unconstrained()
    if (state.fit !== null) return dadviPosterior(um, state.fit, state.response?.covariance)
    if (state.opt === null) return failedPosterior('dadvi', 'no starting point yet')
    // Mid-run: the Gaussian at the current iterate.
    const problem = problemOf(config)
    const eta = fromStorage(state.opt.x, [problem.size], 'float64')
    const run = { gradNorm: infNorm(state.opt.grad), iterations: state.iteration, converged: false }
    return dadviPosterior(um, dadviFit(problem, eta, run, { draws: 0, key: makeKey(0) }))
  }
  const method = defineInferenceMethod<
    DeterministicState,
    Config,
    DeterministicChannels,
    DeterministicPath,
    ModelAnalysis
  >(
    {
      name: options.name ?? 'svi-deterministic',
      family: 'variational',
      description:
        'deterministic ADVI: L-BFGS on a fixed-draw sample-average ELBO of a Gaussian guide, with linear-response covariances',
      config: deterministicKnobs,
      check,
      posterior,
      defaults: { 'svi/elbo': Log(), 'svi/loss': Log() },
      contract: (config): Contract<DeterministicState, DeterministicPath> =>
        defineContract({
          ...channelSources(fitChannels, {
            'svi/elbo': { quantity: 'objective' },
            'svi/gradNorm': { quantity: 'stationarity' },
            'svi/params/*': { role: 'param' },
          }),
          'svi/snapshot': derived<DeterministicState>({
            cost: 'dear',
            description:
              'the posterior of the state as JSON: the Gaussian at the iterate, or the fit (with the corrected covariance) at the end',
            compute: (s) => posteriorJson(posterior(s, config)),
          }),
          ...channelSources(dadviChannels),
        }),
      make: (config): Algorithm<DeterministicState, DeterministicPath> => {
        ensure()
        const problem = problemOf(config)
        const maxIterations = num(config, 'maxIterations')
        const gradTol = num(config, 'gradTol')
        const lbfgsOf = (start: Tensor): ReturnType<typeof lbfgsAlgorithm> =>
          lbfgsAlgorithm((e: Value) => problem.neg(e), start, { gradTol, ftol: 0 })
        const checkDraws = num(config, 'checkDraws')
        const shared = lbfgsOf(problem.start(zeros([problem.dim]), 1))
        return {
          name: 'probprog/svi-deterministic-method',
          config: { draws: num(config, 'draws'), maxIterations, gradTol },
          init: () => {
            ensure()
            return { stage: 'init', opt: null, iteration: 0, fit: null, response: null, failure: null }
          },
          step: (s, ctx) => {
            if (s.stage === 'init') {
              const um = unconstrained()
              const start = findInitialParams(um, program, undefined, {
                key: foldIn(ctx.key, 1),
                strategy: startFor(pick(config, 'init')),
              })
              if (!start.valid)
                return { ...s, stage: 'done', failure: 'no starting point with a finite log density and gradient' }
              const eta0 = problem.start(
                fromStorage(start.unconstrained, [um.dim], 'float64'),
                num(config, 'initScale'),
              )
              return { ...s, stage: 'optimise', opt: lbfgsOf(eta0).init(foldIn(ctx.key, 2)) }
            }
            if (s.stage === 'optimise') {
              const opt = shared.step(
                s.opt as LbfgsState,
                { ...ctx, log: () => undefined, wants: () => false, emit: () => undefined } as never,
              )
              const iteration = s.iteration + 1
              ctx.log('dadvi/stage', 1)
              ctx.log('dadvi/iteration', iteration)
              if (Number.isFinite(opt.value)) {
                ctx.log('svi/elbo', -opt.value)
                ctx.log('svi/loss', opt.value)
              }
              ctx.log('svi/gradNorm', infNorm(opt.grad))
              if (ctx.wants('svi/params/mean'))
                ctx.log(
                  'svi/params/mean',
                  sliceAxis(fromStorage(opt.x, [problem.size], 'float64'), 0, 0, problem.dim) as Tensor,
                )
              if (!Number.isFinite(opt.value))
                return { ...s, opt, iteration, stage: 'done', failure: 'the objective is not finite' }
              return {
                ...s,
                opt,
                iteration,
                stage: opt.stop !== undefined || iteration >= maxIterations ? 'finish' : 'optimise',
              }
            }
            const opt = s.opt as LbfgsState
            ctx.log('dadvi/stage', 2)
            const eta = fromStorage(opt.x, [problem.size], 'float64')
            const fit = dadviFit(
              problem,
              eta,
              { gradNorm: infNorm(opt.grad), iterations: s.iteration, converged: opt.stop?.status === 'converged' },
              { draws: checkDraws, key: foldIn(ctx.key, 3) },
            )
            ctx.log('dadvi/standardError', fit.standardError)
            if (Number.isFinite(fit.fresh.value)) {
              ctx.log('dadvi/freshElbo', fit.fresh.value)
              ctx.log('dadvi/bias', fit.bias.value)
            }
            let response: LinearResponse | null = null
            if (pick(config, 'linearResponse') === 'yes') {
              try {
                response = linearResponseOf(problem, fit)
                ctx.log('dadvi/linearResponse', response.maxChange)
              } catch (e) {
                return { ...s, stage: 'done', fit, failure: e instanceof Error ? e.message : String(e) }
              }
            }
            return { ...s, stage: 'done', fit, response }
          },
          done: (s) => {
            if (s.stage !== 'done') return undefined
            if (s.opt !== null && !Number.isFinite(s.opt.value)) return 'diverged'
            if (s.failure !== null) return 'failed'
            return s.fit?.converged === true ? 'converged' : 'completed'
          },
          reason: (s, _t, status) => {
            if (s.failure !== null) return s.failure
            if (status === 'converged' && s.opt !== null)
              return toleranceStop(
                'the largest component of the gradient fell below the tolerance',
                infNorm(s.opt.grad),
                gradTol,
              )
            return `the optimiser stopped after ${s.iteration} iterations without meeting the gradient tolerance`
          },
          serialise: (s) => ({
            stage: s.stage,
            iteration: s.iteration,
            failure: s.failure,
            opt: s.opt === null ? null : stateToJson({ ...s.opt, lineSearch: undefined, curvature: undefined }),
            fit: s.fit === null ? null : stateToJson(s.fit),
            response: s.response === null ? null : stateToJson(s.response),
          }),
          deserialise: (j: Json) => {
            const o = j as unknown as {
              stage: DeterministicState['stage']
              iteration: number
              failure: string | null
              opt: Json | null
              fit: Json | null
              response: Json | null
            }
            return {
              stage: o.stage,
              iteration: o.iteration,
              failure: o.failure,
              opt: o.opt === null ? null : (stateFromJson(o.opt) as LbfgsState),
              fit: o.fit === null ? null : (stateFromJson(o.fit) as DadviFit),
              response: o.response === null ? null : (stateFromJson(o.response) as LinearResponse),
            }
          },
        }
      },
    },
    deterministicChannels,
  )
  return method
}
