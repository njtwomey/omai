/**
 * The observable trainer base: the trainer base with typed, opt-in channels. A particular declares what its training and
 * its predictions can report (a `ChannelTable` each) and, for a query, the steps behind the answer over the network's
 * output; the base gives the estimator `withObservables`, the fitted value `observed` and `query(x)`. A fit with nothing
 * switched on records only its training curves (the training loss, and the validation loss and metrics once an epoch),
 * so its exposition keeps the `curves` record; `observed` holds only what was switched on, which is recorded beside the
 * curves. The answers of a query are the verbs' own, computed over one forward pass, so a query and a verb cannot
 * disagree. `TRAINER_FIT` and its two forms by kind are what the trainer base itself records.
 *
 * @index structure Observable trainer base: network training with typed, opt-in channels.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import type { IterativeSessionOptions } from '../../estimator/bases/iterative.ts'
import type {
  ChannelListing,
  ModelChannels,
  NoChannels,
  ObservableSession,
  ObservableValue,
  PredictChain,
  WrittenChoices,
} from '../../estimator/bases/observable.ts'
import {
  answeringFitted,
  answeringSession,
  cachedByParams,
  channelListing,
  EMPTY_RUN,
  fitChoice,
  modelQuery,
  withStandardChannels,
} from '../../estimator/bases/observed.ts'
import type { FitOptions, FittedFacts, LearnData, Verbs } from '../../estimator/estimator.ts'
import { estimatorOptions } from '../../estimator/options.ts'
import { asTensor, type Tensor, type TensorLike, toFlat, treePaths } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type Contract,
  channelLogs,
  channelSources,
  matchesPath,
  observedOn,
  onlyWhen,
  type RealSteps,
  type StandardChannels,
  type Step,
  type Steps,
  type Subscription,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../../trace/index.ts'
import type { Module, Params } from '../module/module.ts'
import { activationLogger, type Callback, gradNormLogger, type NormSteps, updateLogger } from '../training/callbacks.ts'
import type { TrainState } from '../training/state.ts'
import { defineTrainer } from './_define-trainer.ts'
import { curveLogs, networkVerbs } from './_trainer.ts'
import type { TrainerEstimator, TrainerFitted, TrainerParams, TrainerParticular, TrainerPath } from './trainer.ts'

/**
 * What every training on the trainer base can report. The names ending in `*` are read as one number per parameter, or
 * per layer's output, at each step (per minibatch). A trainer whose step is an epoch (`unit: 'epoch'`) has the mean
 * of those numbers over the epoch's minibatches, as its training loss is.
 */
export interface TrainerFitChannels {
  readonly 'train/loss': RealSteps
  readonly 'train/gradNorm': RealSteps
  readonly 'train/lr': RealSteps
  readonly 'eval/loss': RealSteps
  readonly 'gradNorm/*': NormSteps
  readonly 'updateNorm/*': NormSteps
  readonly 'updateRatio/*': NormSteps
  readonly 'activation_zeros/*': NormSteps
}

const VALIDATED = 'with validation rows'
const BY_GRADIENT = 'for the minibatch steps of a gradient optimiser'

const byName = (description: string) =>
  onlyWhen(BY_GRADIENT, stepChannel(description, valueTypes.map(valueTypes.real())))

/**
 * The fit channels of a training on the trainer base.
 *
 * @example
 * ```ts
 * import { TRAINER_FIT } from 'omai-engine/nn'
 * Object.keys(TRAINER_FIT).slice(0, 4) // => ['train/loss', 'train/gradNorm', 'train/lr', 'eval/loss']
 * Object.keys(TRAINER_FIT).slice(4) // => ['gradNorm/*', 'updateNorm/*', 'updateRatio/*', 'activation_zeros/*']
 * ```
 */
export const TRAINER_FIT: ChannelTable<TrainerFitChannels> = {
  'train/loss': stepChannels.real('minibatch loss (the epoch’s mean per epoch step)', 'lower'),
  'train/gradNorm': stepChannels.real('global gradient norm'),
  'train/lr': stepChannels.real('learning rate (times the plateau scale)'),
  'eval/loss': onlyWhen(VALIDATED, stepChannels.real('the objective on the validation rows', 'lower')),
  'gradNorm/*': byName('the gradient norm of each parameter'),
  'updateNorm/*': byName('the norm of the update of each parameter, and of all'),
  'updateRatio/*': byName('the norm of each update over the norm of the parameter it changes'),
  'activation_zeros/*': byName('the share of exact zeros in each layer’s output on the minibatch'),
}

/** The channels the training loop's own callbacks write, only where switched on. */
const BY_CALLBACK: readonly string[] = ['gradNorm/*', 'updateNorm/*', 'updateRatio/*', 'activation_zeros/*']

/** The name each layer output's tap is recorded under: the layer's path and kind (`1.relu`, `blocks.0.norm.rmsnorm`). */
const outputSites = (model: Module): ReadonlyMap<string, string> => {
  const out = new Map<string, string>()
  const visit = (module: Module, path: string): void => {
    const kind = module.kind.toLowerCase()
    out.set(path === '' ? 'output' : `${path}.output`, path === '' ? kind : `${path}.${kind}`)
    for (const [n, part] of module.children() as readonly (readonly [string, Module])[])
      visit(part, path === '' ? n : `${path}.${n}`)
  }
  visit(model, '')
  return out
}

/**
 * What a fit can measure at a site: the norm of a parameter's gradient, the norm of its update, that norm over the
 * parameter's, or the share of exact zeros in a layer's output (the dead units of a ReLU).
 */
export type SiteMeasure = 'gradNorm' | 'updateNorm' | 'updateRatio' | 'zeros'

/**
 * Which sites of a network a fit records, by name pattern, for `fit(data, { sites })`. A parameter's site is its path
 * (`0.weight`, `layers.0.ffn_norm.weight`), a layer output's its path and kind (`1.relu`). `*` stands for one part of
 * a name and `**` for any number, and a part ending in `*` for any that begins so.
 *
 * @index structure Which network sites a fit records, chosen by name pattern.
 * @example
 * ```ts
 * import { mlpClassifier } from 'omai-engine/learn'
 * import { type SiteRequest } from 'omai-engine/nn'
 * const sites: SiteRequest = { '*.weight': ['gradNorm', 'updateRatio'], '*.relu': ['zeros'] }
 * const data = { x: [[0, 0], [1, 1], [0, 1], [1, 0]], y: [0, 1, 0, 1] }
 * const fitted = mlpClassifier({ hidden: [3], epochs: 2 }).fit(data, { sites })
 * Object.keys(fitted.observed) // => ['gradNorm/*', 'updateRatio/*', 'activation_zeros/*']
 * ```
 */
export type SiteRequest = Readonly<Record<string, readonly SiteMeasure[]>>

/** The fit channel each measure is read from. */
interface SiteChannel {
  readonly gradNorm: 'gradNorm/*'
  readonly updateNorm: 'updateNorm/*'
  readonly updateRatio: 'updateRatio/*'
  readonly zeros: 'activation_zeros/*'
}

const SITE_CHANNELS: SiteChannel = {
  gradNorm: 'gradNorm/*',
  updateNorm: 'updateNorm/*',
  updateRatio: 'updateRatio/*',
  zeros: 'activation_zeros/*',
}

/**
 * The fit channels switched on when the sites `R` are asked for too. A request typed only as {@link SiteRequest} may
 * switch any of them on, so each of those is possibly `undefined`.
 */
export type WithSites<FC, R extends SiteRequest> = [FC] extends ['all']
  ? FC
  : FC & {
      readonly [M in string extends keyof R ? SiteMeasure : R[keyof R][number] as SiteChannel[M]]: //
      string extends keyof R ? boolean : true
    }

/** The names a request lets through, as `<family>/<site>`; a measure whose pattern matches no site of it is refused. */
function siteNames(model: Module, request: SiteRequest, who: string): ReadonlySet<string> {
  const parameters = Object.keys(treePaths(model.params))
  const sites = outputSites(model)
  const outputs = model.tapNames().flatMap((tapped) => sites.get(tapped) ?? [])
  const out = new Set<string>()
  for (const [pattern, measures] of Object.entries(request))
    for (const measure of measures) {
      const known = measure === 'zeros' ? outputs : parameters
      const matched = known.filter((s) => matchesPath(pattern.replaceAll('.', '/'), s.replaceAll('.', '/')))
      if (matched.length === 0)
        throw new OmaiError(
          'value',
          `${who}: no site for '${measure}' matches '${pattern}' (its sites are ${known.join(', ')})`,
        )
      for (const site of matched) out.add(`${SITE_CHANNELS[measure].slice(0, -1)}${site}`)
    }
  return out
}

/** The callbacks of `nn` that write the channels switched on. */
function loopCallbacks(model: Module, on: readonly string[]): readonly Callback[] {
  const out: Callback[] = []
  if (on.includes('gradNorm/*')) out.push(gradNormLogger())
  if (on.includes('updateNorm/*') || on.includes('updateRatio/*')) out.push(updateLogger())
  if (on.includes('activation_zeros/*')) {
    const sites = outputSites(model)
    out.push(
      activationLogger({
        zeros: true,
        tensors: false,
        filter: (tapped) => sites.has(tapped),
        label: (tapped) => sites.get(tapped) as string,
      }),
    )
  }
  return out
}

/** {@link TrainerFitChannels} of a regressor, with the error on the validation rows. */
export interface RegressorTrainerFitChannels extends TrainerFitChannels {
  readonly 'eval/rmse': RealSteps
}

/**
 * The fit channels of a regressor on the trainer base.
 *
 * @example
 * ```ts
 * import { REGRESSOR_TRAINER_FIT } from 'omai-engine/nn'
 * REGRESSOR_TRAINER_FIT['eval/rmse'].when // => 'with validation rows'
 * ```
 */
export const REGRESSOR_TRAINER_FIT: ChannelTable<RegressorTrainerFitChannels> = {
  ...TRAINER_FIT,
  'eval/rmse': onlyWhen(VALIDATED, stepChannels.real('rmse on the validation rows', 'lower')),
}

/** {@link TrainerFitChannels} of a classifier, with the accuracy on the validation rows. */
export interface ClassifierTrainerFitChannels extends TrainerFitChannels {
  readonly 'eval/accuracy': RealSteps
}

/**
 * The fit channels of a classifier on the trainer base.
 *
 * @example
 * ```ts
 * import { CLASSIFIER_TRAINER_FIT } from 'omai-engine/nn'
 * CLASSIFIER_TRAINER_FIT['eval/accuracy'].written // => 'perStep'
 * ```
 */
export const CLASSIFIER_TRAINER_FIT: ChannelTable<ClassifierTrainerFitChannels> = {
  ...TRAINER_FIT,
  'eval/accuracy': onlyWhen(VALIDATED, stepChannels.real('accuracy on the validation rows', 'higher')),
}

/**
 * The predict channels of a network as steps over one input: `forward` is the network's output there, computed once and
 * shared with the answers.
 */
export type NetworkSteps<Q> = (
  x: TensorLike,
  step: Steps,
  forward: Step<Tensor>,
) => { readonly [N in keyof Q]: Step<Q[N]> }

/** What a particular declares over the observable trainer base. */
export interface ObservableTrainerParticular<H extends object, K extends string, F, Q>
  extends Omit<TrainerParticular<H, K>, 'logs' | 'timing'> {
  /** The hyperparameters after `with(changes)`, when an option among them has to be completed. */
  update?(hyper: H, changes: Partial<H>): H
  /** What a training and a query can report. The loop writes the fit ones by path; `query` gives the others. */
  readonly channels: ModelChannels<F, Q>
  /** The predict channels over the network's parameters and buffers, made with `step('label', compute)`. */
  query(
    model: Module,
    state: { readonly params: Params; readonly buffers: Params },
    data: LearnData,
    hyper: H,
  ): NetworkSteps<Q>
}

/** A fitted value of the observable trainer base: the trainer's, with `observed` and `query(x)`. */
export type ObservableTrainerFitted<B, A, F, Q, FC, C> = ObservableValue<TrainerFitted & B, A, F, Q, FC, C>

/**
 * An estimator on the observable trainer base: the trainer's with its channels listed and `withObservables`. `B` is what
 * the particular's verbs add to a fitted value; `FC` and `C` are the fit and predict channels switched on (none by
 * default).
 */
export interface ObservableTrainerEstimator<
  H extends object,
  K extends string,
  B,
  A,
  F,
  Q,
  FC = NoChannels,
  C = NoChannels,
> extends Omit<TrainerEstimator<H, K>, 'fit' | 'revive' | 'with' | 'session'> {
  /** The training as a session, whose model at a step has the particular's verbs and answers as the fitted one does. */
  session(
    data: LearnData,
    options?: IterativeSessionOptions<TrainerPath<K>>,
  ): ObservableSession<TrainState, TrainerParams, Verbs & FittedFacts & B, A, F, Q, FC, C, never, TrainerPath<K>>
  /** What this model can report: name, phase, how often, description and type of each channel, by phase and name. */
  readonly channels: ChannelListing<F & StandardChannels, Q & StandardChannels>
  /** The same estimator with these channels switched on and every other off: a new model. */
  withObservables<
    const U extends ChannelChoices<F & StandardChannels> = NoChannels,
    const W extends ChannelChoices<Q & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, F & StandardChannels>
    readonly predict?: WrittenChoices<W, Q & StandardChannels>
  }): ObservableTrainerEstimator<H, K, B, A, F, Q, U, W>
  /**
   * Fit, recording at the sites asked for by name too: the channel of each measure asked for is in `observed`, with
   * the sites its patterns match and no others, unless `withObservables` already switched all of it on. A pattern that
   * matches no site is an error that lists them.
   */
  fit<const R extends SiteRequest>(
    data: LearnData,
    options: FitOptions & { readonly sites: R },
  ): ObservableTrainerFitted<B, A, F, Q, WithSites<FC, R>, C>
  fit(data: LearnData, options?: FitOptions): ObservableTrainerFitted<B, A, F, Q, FC, C>
  revive(params: Json): ObservableTrainerFitted<B, A, F, Q, FC, C>
  // Said again with this model's fitted value, so a wrapper infers the fitted type with its channels.
  readonly fitTransform?: (
    data: LearnData,
    options?: FitOptions,
  ) => { readonly fitted: ObservableTrainerFitted<B, A, F, Q, FC, C>; readonly transformed: Tensor }
  with(changes: Partial<H>): ObservableTrainerEstimator<H, K, B, A, F, Q, FC, C>
}

/** The class labels of the rows a network was fitted to, as the trainer base takes them. */
const classesOf = (kind: string, data: LearnData): number[] | undefined =>
  kind === 'classifier' && data.y !== undefined
    ? [...new Set(toFlat(asTensor(data.y)))].sort((a, b) => a - b)
    : undefined

/**
 * An estimator over the observable trainer base.
 *
 * @param p - The particular.
 * @param hyper - Its hyperparameters (default the particular's defaults).
 * @param choices - The channels switched on (default none).
 * @returns The estimator, with `channels` and `withObservables` beside the trainer base's surface.
 * @concept log-contract
 * @index function Build a network estimator with typed, opt-in observables.
 * @example
 * ```ts
 * import { observableTrainer, TRAINER_FIT } from 'omai-engine/nn'
 * import { crossEntropy } from 'omai-engine/losses'
 * import { mlp } from 'omai-engine/nn'
 * import { adam } from 'omai-engine/optim'
 * import { type Tensor, toFlat } from 'omai-engine/tensor'
 * import { type ChannelTable, onceChannel, valueTypes } from 'omai-engine/trace'
 * // Written with its type, so that the model knows what each channel reads as.
 * const predict: ChannelTable<{ readonly 'query/logits': Tensor }> = {
 *   'query/logits': onceChannel('the output of the network', valueTypes.float64(['queries', 'classes'])),
 * }
 * const net = observableTrainer({
 *   name: 'tiny-mlp', kind: 'classifier', defaults: {},
 *   channels: { fit: TRAINER_FIT, predict },
 *   model: (_d, _h, key) => mlp([2, 4, 2], { key }),
 *   objective: () => (p, t) => crossEntropy(p, t),
 *   optimiser: (lr) => adam({ learningRate: lr }),
 *   settings: () => ({ learningRate: 0.05, epochs: 2, batchSize: 2 }),
 *   query: () => (_x, _step, forward) => ({ 'query/logits': forward }),
 * })
 * const data = { x: [[0, 0], [1, 1], [0, 1], [1, 0]], y: [0, 1, 0, 1] }
 * const fitted = net.withObservables({ fit: { 'train/loss': true }, predict: 'all' }).fit(data)
 * toFlat(fitted.observed['train/loss'].values).length // => 4
 * toFlat(fitted.query([[0, 0]]).observed['query/logits']).length // => 2
 * ```
 */
export function observableTrainer<H extends object, K extends string, B, A, F, Q, FC = NoChannels, C = NoChannels>(
  p: ObservableTrainerParticular<H, K, F, Q>,
  hyper: H = p.defaults,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> } = {},
): ObservableTrainerEstimator<H, K, B, A, F, Q, FC, C> {
  return trainerWith<H, K, B, A, F, Q, FC, C>(p, hyper, choices)
}

/** {@link observableTrainer}, recording too at the sites one fit asks for. */
function trainerWith<H extends object, K extends string, B, A, F, Q, FC, C>(
  p: ObservableTrainerParticular<H, K, F, Q>,
  hyper: H,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> },
  sites?: SiteRequest,
): ObservableTrainerEstimator<H, K, B, A, F, Q, FC, C> {
  const tables = withStandardChannels(p.channels)
  type FitChoices = ChannelChoices<F & StandardChannels> | undefined
  type PredictChoices = ChannelChoices<Q & StandardChannels> | undefined
  const predictChosen = choices.predict as unknown as PredictChoices
  const asked = choices.fit as unknown as FitChoices
  // What `withObservables` switched on is recorded at every site; what only the sites ask for, at those they match.
  const switched = fitChoice(tables.fit, asked, p.name)
  const added = [...new Set(Object.values(sites ?? {}).flat())].map((measure) => {
    const family = SITE_CHANNELS[measure]
    if (family === undefined) throw new OmaiError('value', `${p.name}: there is no site measure '${measure}'`)
    return family
  })
  const chosen = added.every((family) => switched.names.includes(family as keyof F & string))
    ? switched
    : fitChoice(
        tables.fit,
        { ...(asked as object), ...Object.fromEntries(added.map((family) => [family, true])) } as FitChoices,
        p.name,
      )
  const kept = (model: Module): ((name: string) => boolean) => {
    const whole = switched.names.filter((n) => BY_CALLBACK.includes(n)).map((n) => n.slice(0, -1))
    const matched = siteNames(model, sites as SiteRequest, p.name)
    return (name) => matched.has(name) || whole.some((family) => name.startsWith(family))
  }
  // A wrong predict choice is refused here, when the model is made, not at its first query.
  channelLogs(tables.predict, predictChosen, p.name)
  type Chained = (x: TensorLike, step: Steps) => PredictChain<A, Q>
  // The chain behind each query handed out, so that `withObservables` on a fitted value can ask it again.
  const chains = new WeakMap<object, Chained>()
  const build = cachedByParams((made: { params: Params; model: Module; buffers: Params; data: LearnData }): Chained => {
    const { model, data } = made
    const state = { params: made.params, buffers: made.buffers }
    const own: Verbs = p.verbs?.(model, state, data, hyper) ?? {}
    const channels = p.query(model, state, data, hyper)
    const classes = classesOf(p.kind, data)
    return (x, step) => {
      const forward = step(
        'forward',
        () => model.apply(state.params, asTensor(x), { train: false, buffers: state.buffers }) as Tensor,
      )
      const verbs: Verbs = { ...networkVerbs(p.kind, model, state, classes, () => forward()), ...own }
      const answers: Record<string, Step<unknown>> = {}
      const { predict, predictProba, transform } = verbs
      if (predict !== undefined) answers['predicted'] = step('predicted', () => predict(x))
      if (predictProba !== undefined) answers['proba'] = step('proba', () => predictProba(x))
      if (transform !== undefined) answers['transformed'] = step('transformed', () => transform(x))
      return { answers: answers as PredictChain<A, Q>['answers'], channels: channels(x, step, forward) }
    }
  })
  const base = defineTrainer<H, K>(
    {
      ...p,
      // With nothing switched on a fit still records its training curves; what is switched on is recorded beside them.
      logs: (known) => ({ ...curveLogs(known), ...(chosen.logs as object) }) as unknown as Subscription<TrainerPath<K>>,
      ...(chosen.timing === undefined ? {} : { timing: chosen.timing }),
      observers: (model) => ({
        callbacks: loopCallbacks(model, chosen.names),
        families: BY_CALLBACK.filter((family) => chosen.names.includes(family as keyof F & string)),
        ...(sites === undefined ? {} : { keep: kept(model) }),
      }),
      // The base declares the `eval/` paths itself when there are validation rows, so a run without them declares one
      // only when its channel is switched on, as for what the loop's callbacks write: the run's header stays what it
      // was before the channel existed.
      contract: (data, h) =>
        ({
          ...Object.fromEntries(
            Object.entries(channelSources(p.channels.fit)).filter(
              ([path]) =>
                (!path.startsWith('eval/') && !BY_CALLBACK.includes(path)) ||
                chosen.names.includes(path as keyof F & string),
            ),
          ),
          ...p.contract?.(data, h),
        }) as unknown as Contract<TrainState, K>,
      verbs: (model, state, data, h) => {
        const chain = build({ params: state.params, buffers: state.buffers, model, data })
        const query = modelQuery<A, Q, C, never>(p.name, tables.predict, predictChosen, chain)
        chains.set(query, chain)
        return { ...p.verbs?.(model, state, data, h), query }
      },
    },
    hyper,
  )
  type Value_ = ObservableTrainerFitted<B, A, F, Q, FC, C>
  const finish = (fitted: TrainerFitted, observed: Readonly<Record<string, unknown>>): Value_ => {
    const chain = chains.get((fitted as unknown as { readonly query: object }).query) as Chained
    return answeringFitted(fitted, observed, p.name, tables.predict, predictChosen, chain) as Value_
  }
  // `explain: false` records no curves, as on the trainer base; what is switched on is recorded all the same.
  const withLogs = <T extends { readonly logs?: unknown; readonly explain?: boolean }>(options: T): T =>
    options.logs === undefined && options.explain === false && chosen.names.length > 0
      ? { ...options, logs: chosen.logs }
      : options
  return {
    ...base,
    channels: channelListing(tables),
    withObservables: (next: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> }) =>
      observableTrainer(p, hyper, next),
    fit: (data: LearnData, options: FitOptions & { readonly sites?: SiteRequest } = {}): unknown => {
      if (options.sites !== undefined) {
        const { sites: at, ...rest } = options
        return trainerWith<H, K, B, A, F, Q, FC, C>(p, hyper, choices, at).fit(data, rest)
      }
      const given: FitOptions = withLogs(options)
      const fitted = base.fit(data, given)
      const logs = chosen.readUnder(given.logs ?? 'defaults')
      return finish(fitted, observedOn(fitted.run, tables.fit, chosen.names, logs))
    },
    revive: (params: Json) => finish(base.revive(params), observedOn(EMPTY_RUN, tables.fit, chosen.names, 'off')),
    with: (changes: Partial<H>) => observableTrainer(p, estimatorOptions(p.name, hyper, changes, p.update), choices),
    session: (data: LearnData, options: IterativeSessionOptions<TrainerPath<K>> = {}) => {
      const given = withLogs(options)
      const logs = chosen.readUnder((given.logs ?? 'defaults') as Subscription)
      return answeringSession(base.session(data, given), (fitted, tape) =>
        finish(fitted as TrainerFitted, observedOn(tape, tables.fit, chosen.names, logs)),
      )
    },
  } as unknown as ObservableTrainerEstimator<H, K, B, A, F, Q, FC, C>
}
