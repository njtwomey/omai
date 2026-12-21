/**
 * `variationalMethod`, the one factory of the stochastic variational methods: it builds a method from a `VariationalSpec`, a
 * declaration of which guides it offers (a selection from the `guides` table), how its ELBO estimator is chosen (entries of
 * the `estimators` table), whether it has an `init` knob (the `inits` table) and the knobs of its own. Every kind the library
 * has on a program with a guide (`svi`, `svi-trace-graph`, `svi-trace-enum`, `svi-stl`, `svi-renyi`, `svi-structured`,
 * `svi-mixture`, the amortised method) is a spec given to this function, so they share one way to build the guide, cache the
 * supports of its parameters, constrain a state, build the posterior (`variationalPosterior`), wrap the estimator, step the
 * optimiser and log the tape; each keeps its own name, its own `Space` and its own knob defaults. The step is one optimiser step.
 * The file was `_variational.ts` and private to the folder; it is public now, so a page can build a method of its own.
 */

import { type Json, OmaiError } from '../../../base/index.ts'
import { type GradientTransformation, globalNorm, optimisers, schedules } from '../../../optim/index.ts'
import { foldIn, type Key } from '../../../random/index.ts'
import { completeOption, type DictSpace, dict, type Space } from '../../../space/index.ts'
import { arange, concat, flatten, item, primalOf, stack, sub, type Tensor, toFlat } from '../../../tensor/index.ts'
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
  onlyWhen,
  type RealSteps,
  type StepContext,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../../../trace/index.ts'
import type { SampleSite } from '../../handlers.ts'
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
  yes,
} from '../../inference/_support.ts'
import { defineInferenceMethod, type InferenceMethod, type SiteValues, type Verdict } from '../../inference/method.ts'
import type { Model } from '../../primitives.ts'
import { subsampled } from '../engines/_subsample.ts'
import { type SviState, sviAlgorithm, sviFitSignals, sviGuideParams } from '../engines/svi.ts'
import { type ElboEstimator, type Particle, particle } from '../estimators/elbo.ts'
import { gradientMoments } from '../estimators/elbo-diagnostics.ts'
import type { AutoGuide } from '../guides/guides.ts'
import { constrain, toRecord } from '../params/guide-params.ts'
import { latentsVerdict } from '../registry/checks.ts'
import type { Bound, EstimatorEntry, GuideBuildOptions, GuideEntry } from '../registry/define.ts'
import { estimators } from '../registry/estimators.ts'
import { type GuideSelection, guides, selectGuides } from '../registry/guides.ts'
import { inits } from '../registry/inits.ts'
import {
  guideBuildKnobNames,
  guideKnobNames,
  guideKnobs,
  initKnob,
  loopKnobs,
  optimiserKnobs,
} from '../registry/knobs.ts'
import { boundOf, diagnoseFit, diagnoseKnobs, variationalPosterior } from './variational-posterior.ts'

/** The paths the variational methods log (`svi/diag/*` carries what the estimator reports about itself). */
export type VariationalPath =
  | 'svi/elbo'
  | 'svi/loss'
  | 'svi/surrogate'
  | 'svi/smoothed'
  | 'svi/gradNorm'
  | 'svi/gradVariance'
  | 'svi/start'
  | `svi/diag/${string}`
  | `svi/params/${string}`
  | 'svi/snapshot'
  | 'svi/fit'

/** What a variational method of the `svi/` family can report. */
export interface VariationalChannels {
  readonly 'svi/elbo': RealSteps
  readonly 'svi/loss': RealSteps
  readonly 'svi/surrogate': RealSteps
  readonly 'svi/smoothed': RealSteps
  readonly 'svi/gradNorm': RealSteps
  readonly 'svi/gradVariance': RealSteps
  readonly 'svi/start': CountSteps
  /** What the estimator reports about its last estimate, by name. */
  readonly 'svi/diag/*': Stepped<readonly Readonly<Record<string, number>>[]>
  /** The guide's parameters on the unconstrained scale, by name. */
  readonly 'svi/params/*': Stepped<readonly SiteValues[]>
}

/** A method that `variationalMethod` builds. */
export type VariationalMethod = ObservableMethod<
  InferenceMethod<SviState, Config, VariationalPath, ModelAnalysis>,
  VariationalChannels
>

const variationalChannels: ChannelTable<VariationalChannels> = {
  // The method's contract says which bound the number is for its configuration.
  'svi/elbo': stepChannels.real('the number the fit raises: a bound on the log evidence for most estimators', 'higher'),
  'svi/loss': stepChannels.real(
    'minus svi/elbo, the number the fit lowers (for the estimators whose gradient is taken of a surrogate it is not that surrogate: svi/surrogate is)',
    'lower',
  ),
  'svi/surrogate': stepChannels.real(
    'the value of the surrogate loss whose gradient the optimiser follows: minus svi/elbo for the plain estimators, not for those with score-function terms or stopped gradients',
    'lower',
  ),
  'svi/smoothed': stepChannels.real('the ELBO as a moving average (what the tolerance reads)', 'higher'),
  'svi/gradNorm': stepChannels.real('the norm of the gradient the optimiser was given', 'lower'),
  'svi/gradVariance': onlyWhen(
    'varianceEvery above 0',
    stepChannels.real(
      'the total variance of the gradient estimator at the current state, over repeated estimates',
      'lower',
    ),
  ),
  'svi/start': onlyWhen(
    'restarts above 0',
    stepChannels.integer(
      'the start the run is on: its pilot while the restarts run, then the one that won (logged when restarts > 0)',
    ),
  ),
  'svi/diag/*': onlyWhen(
    'an estimator that reports diagnostics',
    stepChannel(
      'what the estimator reports about its last estimate (baselines, costs, cells, weights)',
      valueTypes.map(valueTypes.real()),
    ),
  ),
  'svi/params/*': stepChannel(
    'a guide parameter on the unconstrained scale (one path per parameter)',
    valueTypes.map(valueTypes.float64(['...'])),
  ),
}

/** One option of an estimator knob: the entry of the `estimators` table it stands for, and the knobs of the method it reads. */
export interface EstimatorChoice {
  /** The name in the `estimators` table. */
  readonly entry: string
  /** The knobs of the configuration the estimator is made from (default: all of them); `[]` makes it at its own defaults. */
  readonly reads?: readonly string[]
}

/** How a method gets its estimator: one entry for good, or a knob whose options are entries. */
export type EstimatorSpec =
  | string
  | {
      /** The name of the knob in the method's `Space` (`elbo`, `estimator`). Its options must be the keys of `options`. */
      readonly knob: string
      /** The knob's values and the entry each stands for. */
      readonly options: Readonly<Record<string, string | EstimatorChoice>>
    }

/** What a variational method is made of. */
export interface VariationalSpec {
  /** The method's name (the tape's prefix is `svi/` for all of them). */
  readonly name: string
  readonly description: string
  /**
   * The guides on offer, selected from the `guides` table (the first is the default), or `{ own }` for a method whose guide is
   * one entry of the table with knobs of its own, which the method lists among its own knobs and builds through its options.
   */
  readonly guides: GuideSelection | { readonly own: string }
  /** The estimator: an entry of the `estimators` table, or the knob that chooses among entries. */
  readonly estimator: EstimatorSpec
  /**
   * The method's own knobs, in order: the estimator's knobs (and the estimator knob, where it has one). The guide knobs, the
   * `init` knob (when `init`) and the optimiser knobs are put around them.
   */
  readonly knobs: Readonly<Record<string, Space>>
  /** Whether the method offers the `init` knob, the starts of the `inits` table (default true; `false` leaves it out). */
  readonly init?: boolean
  /**
   * The default of the `initScale` knob, the scale the guide starts at, for an objective with no signal where the guide has
   * no mass (default the loop's 0.1).
   */
  readonly initScale?: number
  /** For a guide made by a function of the configuration: the knobs it reads (they key the guide's cache). */
  readonly guideKnobs?: readonly string[]
  /**
   * The method's own verdict on a model, in place of the one every method of the family has (a continuous latent site): given
   * the analysis, the program and whether the guide is written by hand. A method for discrete latents has no use for a continuous
   * one, and one that relaxes them reads the program.
   */
  readonly check?: (analysis: ModelAnalysis, program: Model, custom: boolean) => Verdict
  /**
   * The method's own test of a run that has run off, at every step on the guide's constrained parameters and the estimator's
   * state, with the step and fresh draws of the guide on request (`probe`): the reason the run diverged, or `undefined`. An
   * objective whose estimate can run away without a non-finite value (the CUBO of a guide that collapses onto a point, or of
   * one narrower than the posterior) says so here, and the run ends `diverged` with the reason.
   */
  readonly runaway?: (
    params: Readonly<Record<string, Tensor>>,
    config: Config,
    estimatorState: unknown,
    probe: RunawayProbe,
  ) => string | undefined
}

/** What a method's runaway test can ask of the run beyond the parameters: the step, and fresh draws of the guide. */
export interface RunawayProbe {
  /** The step of the run. */
  readonly step: number
  /**
   * `count` fresh draws of the guide at the step's parameters: their log importance weights log p(z, x) - log q(z), `[count]`,
   * and the latent values, every site flattened and put side by side, `[count, d]`.
   */
  readonly draws: (count: number) => { readonly logWeights: Tensor; readonly values: Tensor }
}

/** `count` draws of the guide at `params`, made from `key`: their log importance weights and their latent values. */
function guideDraws(
  key: Key,
  model: Model,
  guide: Model,
  params: Readonly<Record<string, Tensor>>,
  count: number,
): { readonly logWeights: Tensor; readonly values: Tensor } {
  const parts = toFlat(arange(count)).map((i) => particle(foldIn(key, i), model, guide, undefined, params))
  const latents = (p: Particle): Tensor =>
    concat(
      [...p.guideTrace.sites.values()]
        .filter((s): s is SampleSite => s.type === 'sample' && !s.isObserved && !s.isFactor)
        .map((s) => flatten(primalOf(s.value)) as Tensor),
    )
  return {
    logWeights: stack(parts.map((p) => primalOf(sub(p.logP, p.logQ)))) as Tensor,
    values: stack(parts.map(latents)) as Tensor,
  }
}

/** Options of a variational method's factory. */
export interface VariationalOptions {
  readonly name?: string
  /** A guide written by hand, in place of the automatic guide the `guide` knob names. */
  readonly guide?: Model
  /** A function of the configuration that builds a guide (an amortised guide whose encoder's size is a knob). */
  readonly guideFrom?: (config: Config) => Model
}

/** A numeric knob that an older configuration may lack: its value, else the fallback (which is the knob's default). */
const knob = (config: Config, name: string, fallback: number): number => {
  const v = config[name]
  return typeof v === 'number' ? v : fallback
}

const choiceOf = (option: string | EstimatorChoice): EstimatorChoice =>
  typeof option === 'string' ? { entry: option } : option

/**
 * The `Space` of a method: the guide choice and the knobs of the guide families (when the spec offers guides), the `init`
 * knob (when it has one), the method's own knobs, the diagnosis knobs and the optimiser knobs, in that order.
 *
 * @param spec - The method's spec.
 * @returns The knobs.
 * @throws OmaiError with code `value` when the estimator knob is not among the spec's knobs, is not a choice of its options,
 *   or an option names an entry that is not in the `estimators` table.
 * @concept variational-inference
 * @example
 * ```ts
 * import { stlSpec, variationalKnobs } from 'omai-engine/probprog/variational/methods'
 * Object.keys(variationalKnobs(stlSpec).spaces).slice(0, 2) // => ['guide', 'rank']
 * ```
 */
export function variationalKnobs(spec: VariationalSpec): DictSpace {
  if (typeof spec.estimator === 'string') estimators.get(spec.estimator)
  else {
    const { knob, options } = spec.estimator
    const space = spec.knobs[knob]
    const values = Object.keys(options)
    if (
      space?.kind !== 'choice' ||
      space.options.length !== values.length ||
      !values.every((v) => space.options.includes(v))
    )
      throw new OmaiError(
        'value',
        `${spec.name}: the knob '${knob}' must be a choice of ${values.join(', ')}, the options of its estimator`,
      )
    for (const option of Object.values(options)) estimators.get(choiceOf(option).entry)
  }
  if ('own' in spec.guides) guides.get(spec.guides.own)
  const names = 'own' in spec.guides ? undefined : selectGuides(spec.guides).map((g) => g.name)
  return dict({
    ...(names === undefined ? {} : guideKnobs(names)),
    ...(spec.init === false ? {} : initKnob),
    ...spec.knobs,
    ...loopKnobs,
    ...(spec.initScale === undefined
      ? {}
      : { initScale: { ...loopKnobs['initScale'], default: spec.initScale } as Space }),
    ...diagnoseKnobs,
    ...optimiserKnobs,
  })
}

/** The entry of the `estimators` table a configuration makes its estimator from (the one the spec names, or the knob picks). */
function estimatorEntry(
  spec: VariationalSpec,
  config: Config,
): { readonly entry: EstimatorEntry; readonly given: Config } {
  if (typeof spec.estimator === 'string') return { entry: estimators.get(spec.estimator), given: config }
  const { knob, options } = spec.estimator
  const value = pick(config, knob)
  const option = options[value]
  if (option === undefined) throw new OmaiError('value', `${spec.name}: no estimator for ${knob} = '${value}'`)
  const { entry, reads } = choiceOf(option)
  const given: Record<string, unknown> =
    reads === undefined ? { ...config } : Object.fromEntries(reads.map((k) => [k, config[k]]))
  return { entry: estimators.get(entry), given: given as Config }
}

/** The estimator of a configuration, from the entry the spec names (or the one the estimator knob picks). */
function estimatorOf(spec: VariationalSpec, config: Config): ElboEstimator {
  const { entry, given } = estimatorEntry(spec, config)
  return entry.make(given)
}

// What the number an estimator reports is, by the `bound` its entry declares.
const BOUND_TEXT: Readonly<Record<Bound, string>> = {
  lower: 'an estimate of a lower bound on the log evidence',
  upper:
    'an estimate of an upper bound on the log evidence that the fit lowers: svi/loss is the estimate of the bound and svi/elbo is minus it',
  surrogate:
    'an estimate of a lower bound on the log evidence; the gradient is taken of a surrogate loss, whose value is svi/surrogate',
  none: 'not a bound on the log evidence',
}

/**
 * What `svi/elbo` is for a configuration, said from the `bound` of the entries it is made of: a guide that is not a bound
 * (the point mass of `autoDelta`, the mode of `autoLaplace`) makes the number the log joint at its fit whatever the estimator;
 * otherwise it is the estimator's own bound, with the entry's note about what it targets.
 */
function elboDescription(spec: VariationalSpec, config: Config, custom: boolean): string {
  const { entry, given } = estimatorEntry(spec, config)
  const guideName = 'own' in spec.guides ? spec.guides.own : custom ? undefined : config['guide']
  const guide: GuideEntry | undefined =
    typeof guideName === 'string' && guides.has(guideName) ? guides.get(guideName) : undefined
  if (guide !== undefined && guide.bound === 'none')
    return `the objective of the ${guide.name} fit, which is not a bound on the log evidence: ${guide.note ?? guide.summary}`
  const bound = typeof entry.bound === 'function' ? entry.bound(given) : entry.bound
  return `${entry.name} estimator: ${BOUND_TEXT[bound]}${entry.note === undefined ? '' : `; ${entry.note}`}`
}

/**
 * Build a method from a spec: SVI with the spec's estimator, one optimiser step per step, the ELBO, loss, gradient norm,
 * the estimator's own diagnostics and the parameters on the tape, the state serialisable, `posterior(state)` the
 * variational posterior of the parameters at that step.
 *
 * @param model - A bound spec, or a program closed over its data.
 * @param spec - The guides, estimator, knobs and starts of the method.
 * @param options - A name and a hand-written guide.
 * @returns The method.
 * @concept variational-inference
 * @index function Build a variational method from a spec: guides and estimators read from the registry tables.
 * @example
 * ```ts
 * import { sviSpec, variationalMethod } from 'omai-engine/probprog/variational/methods'
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { item } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const method = variationalMethod(model, sviSpec)
 * const s = session(method, { steps: 1500, mode: 'eager', config: { learningRate: 0.05 } })
 * Math.abs(item(method.posterior?.(s.state, s.config).mean('m') ?? 0) - 1) < 0.15 // => true
 * ```
 */
export function variationalMethod(
  model: MethodModel,
  spec: VariationalSpec,
  options: VariationalOptions = {},
): VariationalMethod {
  const program = programOf(model)
  const name = options.name ?? spec.name
  const knobs = variationalKnobs(spec)
  const cached = new Map<string, AutoGuide<void> | Model>()
  const custom = options.guide !== undefined || options.guideFrom !== undefined
  // The program the run draws its minibatches from: the one given, with every plate larger than `subsample` subsampled.
  const programs = new Map<number, Model>()
  const programFor = (config: Config): Model => {
    const size = knob(config, 'subsample', 0)
    let p = programs.get(size)
    if (p === undefined) {
      p = subsampled(program, size)
      programs.set(size, p)
    }
    return p
  }
  /** What the guide is built with beyond the program: the initial scale and the initialisation strategy the `init` knob names. */
  const buildOptions = (config: Config): GuideBuildOptions => {
    const initName = config['init']
    const strategy = typeof initName === 'string' && inits.has(initName) ? inits.get(initName).strategy : undefined
    return {
      ...(typeof config['initScale'] === 'number' ? { initScale: config['initScale'] } : {}),
      ...(strategy === undefined ? {} : { init: strategy() }),
    }
  }
  const keyNames = spec.guideKnobs ?? [...guideKnobNames, ...guideBuildKnobNames]
  const keyOf = (config: Config): string => JSON.stringify(keyNames.map((k) => config[k] ?? null))
  const guideFor = (config: Config): AutoGuide<void> | Model => {
    const cacheKey = keyOf(config)
    let g = cached.get(cacheKey)
    if (g !== undefined) return g
    if (options.guideFrom !== undefined) g = options.guideFrom(config)
    else if (options.guide !== undefined) g = options.guide
    else if ('own' in spec.guides)
      throw new OmaiError('value', `${name}: the method needs a guide given in its options`)
    else g = guides.get(pick(config, 'guide')).make(programFor(config), config, buildOptions(config))
    cached.set(cacheKey, g)
    return g
  }
  const startCache = new Map<string, Record<string, Tensor> | undefined>()
  /** The start the `init` knob asks for (computed once per guide configuration), or none where the guide cannot start there. */
  const startOf = (config: Config): Record<string, Tensor> | undefined => {
    const initName = typeof config['init'] === 'string' ? config['init'] : 'random'
    if (custom || initName === 'random') return undefined
    const guide = guides.get(pick(config, 'guide'))
    if (!guide.starts.includes(initName)) return undefined
    const cacheKey = `${initName}|${keyOf(config)}`
    if (!startCache.has(cacheKey))
      startCache.set(cacheKey, inits.get(initName).start(program, guide, config) as Record<string, Tensor> | undefined)
    return startCache.get(cacheKey)
  }
  const posterior = (state: SviState, config: Config) => {
    const g = guideFor(config)
    return variationalPosterior(g, toRecord(constrain(sviGuideParams(state))), state.elbo, {
      program,
      bound: boundOfConfig(g, config),
      signals: sviFitSignals(state),
      tol: num(config, 'tol'),
      ...(flag(config, 'diagnose') ? { diagnose: num(config, 'diagnoseDraws') } : {}),
    })
  }
  /** The importance checks of the state's guide, the record `diagnoseFit` puts on the posterior. */
  const fitOf = (state: SviState, config: Config): Json => {
    const built = posterior(state, { ...config, diagnose: false })
    return diagnoseFit(built, { draws: num(config, 'diagnoseDraws'), bySite: true }).diagnostics['fit'] as Json
  }
  /** What the number of this configuration is (a bound or not): the guide's and the estimator's declarations. */
  const boundOfConfig = (g: AutoGuide<void> | Model, config: Config) => {
    try {
      return boundOf((g as Partial<AutoGuide<void>>).kind ?? 'custom', estimatorOf(spec, config).name, config)
    } catch {
      return 'none' as const
    }
  }
  // A guide written by hand is the user's own: the method needs only a likelihood.
  const check = (a: ModelAnalysis) =>
    spec.check !== undefined
      ? spec.check(a, program, custom)
      : custom
        ? yes('a guide written by hand')
        : latentsVerdict(a)
  const ensure = guard(name, model, check)
  const method = defineInferenceMethod<SviState, Config, VariationalChannels, VariationalPath, ModelAnalysis>(
    {
      name,
      family: 'variational',
      description: spec.description,
      config: knobs,
      check,
      posterior,
      defaults: { 'svi/elbo': Log(), 'svi/loss': Log() },
      contract: (config): Contract<SviState, VariationalPath> => {
        const sources = channelSources(variationalChannels, {
          'svi/elbo': { quantity: 'objective' },
          'svi/gradNorm': { quantity: 'stationarity' },
          'svi/params/*': { role: 'param' },
        })
        // `svi/fit` is there only with the `diagnose` knob on, hence the cast.
        return defineContract({
          ...sources,
          'svi/elbo': { ...sources['svi/elbo'], description: elboDescription(spec, config, custom) },
          'svi/snapshot': derived<SviState>({
            cost: 'dear',
            description: 'the variational posterior of the state as JSON: means, sds, quantiles',
            compute: (s) => posteriorJson(posterior(s, config)),
          }),
          // Only with `diagnose` on: a run that logs every path would otherwise diagnose its guide at every step.
          ...(flag(config, 'diagnose')
            ? {
                'svi/fit': derived<SviState>({
                  cost: 'dear',
                  description:
                    'how good the guide of the state is: Pareto k-hat, ESS, evidence, gap, the ELBO site by site and a verdict',
                  compute: (s) => fitOf(s, config),
                }),
              }
            : {}),
        }) as Contract<SviState, VariationalPath>
      },
      make: (config, key) => {
        const estimator = estimatorOf(spec, config)
        let last: Readonly<Record<string, number>> = {}
        let surrogate = Number.NaN
        // The estimator and the optimiser are seen through wrappers that keep what the tape wants of one step.
        const watched: ElboEstimator = {
          ...estimator,
          estimate: (k, m, g, d, p, s) => {
            const r = estimator.estimate(k, m, g, d, p, s)
            last = r.diagnostics ?? {}
            surrogate = item(primalOf(r.loss))
            return r
          },
        }
        const inner0: GradientTransformation = optimisers.make(completeOption(optimisers, config['optimiser']))(
          schedules.make(completeOption(schedules, config['schedule']))(num(config, 'learningRate')),
        )
        let gradNorm = Number.NaN
        const optimiser: GradientTransformation = {
          ...inner0,
          update: (grads, state, params) => {
            gradNorm = item(primalOf(globalNorm(grads)))
            return inner0.update(grads, state, params)
          },
        }
        const guide = guideFor(config)
        const initParams = spec.init === false ? undefined : startOf(config)
        const runProgram = programFor(config)
        const inner = sviAlgorithm(runProgram, undefined, {
          ...(initParams === undefined ? {} : { initParams }),
          guide: guide as Model,
          elbo: watched,
          optimiser,
          tol: num(config, 'tol'),
          patience: knob(config, 'patience', 3),
          minSteps: knob(config, 'minSteps', 100),
          window: knob(config, 'window', 50),
          maxParam: knob(config, 'maxParam', 1e6),
          blowUp: knob(config, 'blowUp', 100),
          clipNorm: knob(config, 'clipNorm', 0),
          warmup: knob(config, 'warmup', 0),
          average: knob(config, 'average', 0),
          restarts: knob(config, 'restarts', 0),
          restartSteps: knob(config, 'restartSteps', 100),
          restartPerturbation: knob(config, 'restartPerturbation', 0.5),
        })
        const alg = restorable(inner, foldIn(key, 0), {
          to: inner.codec.to,
          from: inner.codec.from,
        })
        const varianceEvery = num(config, 'varianceEvery')
        const repeats = num(config, 'varianceRepeats')
        return {
          ...alg,
          init: (k) => {
            ensure()
            return alg.init(k)
          },
          step: (s, ctx) => {
            const stepped = alg.step(s, ctx as unknown as StepContext)
            const ranOff =
              spec.runaway === undefined || stepped.failure !== null
                ? undefined
                : spec.runaway(toRecord(constrain(stepped.params)), config, stepped.elboState, {
                    step: ctx.t,
                    draws: (count) =>
                      guideDraws(
                        foldIn(ctx.key, 0x7a12),
                        runProgram,
                        guide as Model,
                        toRecord(constrain(stepped.params)),
                        count,
                      ),
                  })
            const next = ranOff === undefined ? stepped : { ...stepped, failure: ranOff }
            if (Number.isFinite(next.elbo)) {
              ctx.log('svi/elbo', next.elbo)
              ctx.log('svi/loss', -next.elbo)
            }
            if (Number.isFinite(surrogate) && ctx.wants('svi/surrogate')) ctx.log('svi/surrogate', surrogate)
            if (Number.isFinite(next.smoothed)) ctx.log('svi/smoothed', next.smoothed)
            if (Number.isFinite(gradNorm)) ctx.log('svi/gradNorm', gradNorm)
            const r = s.restart
            if (r !== null) ctx.log('svi/start', r.index < r.starts ? r.index : r.winner)
            for (const [k, v] of Object.entries(last)) if (Number.isFinite(v)) ctx.log(`svi/diag/${k}`, v)
            for (const [k, value] of Object.entries(toRecord(next.params))) {
              const path = `svi/params/${k}` as const
              if (ctx.wants(path)) ctx.log(path, value)
            }
            if (varianceEvery > 0 && ctx.wants('svi/gradVariance') && ctx.t % varianceEvery === 0) {
              const g = guide
              const params = toRecord(constrain(next.params))
              const m = gradientMoments({
                estimator: estimator,
                model: runProgram,
                guide: g as Model,
                data: undefined,
                params,
                key: foldIn(ctx.key, 0x7a11),
                repeats,
                state: next.elboState,
              })
              ctx.log('svi/gradVariance', m.totalVariance)
            }
            return next
          },
        }
      },
    },
    variationalChannels,
  )
  return method
}
