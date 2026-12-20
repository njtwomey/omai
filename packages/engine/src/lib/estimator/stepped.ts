/**
 * Sessions for one-call fits that iterate. The fit stays as it is; `method` and `session` step the same loop on the
 * observable base, so its state can be read, sought, probed and forked at every iteration. An estimator says how to set
 * the loop up over a dataset, and the channels a session records at a step are the fit's own.
 *
 * @index structure Sessions for one-call fits that iterate: the fit's loop, stepped.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { Key } from '../random/index.ts'
import type { Value } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelChoices,
  type Config,
  type Contract,
  channelSources,
  channels,
  type Method,
  type MetricQuantity,
  openRun,
  type Span,
  type StandardChannels,
  stateFromJson,
  stateToJson,
  type TensorSource,
  type TraceSchema,
} from '../trace/index.ts'
import type { IterativeSession, IterativeSessionOptions } from './bases/iterative.ts'
import { type NoChannels, observable, type WrittenChoices } from './bases/observable.ts'
import {
  type DirectParticular,
  type DirectValue,
  type ObservableDirectEstimator,
  observableEstimator,
} from './bases/observable-direct.ts'
import { fitOptionsOf } from './bases/session-verbs.ts'
import {
  type FitOptions,
  type FittedFacts,
  type Hyper,
  type LearnData,
  type Verbs,
  withDefaultScore,
} from './estimator.ts'
import { estimatorOptions } from './options.ts'

/** The loop of a one-call fit set up over a dataset: what a session steps. */
export interface SteppedLoop<S, P> {
  /**
   * The fit's own loop (`init`, `step`, `done`, `reason`). Everything a step needs is in the state, so that a session
   * can go back to an earlier one; a state `stateToJson` accepts needs no `serialise` of its own.
   */
  readonly algorithm: Algorithm<S>
  /** The parameters at a state. Where the loop ends they are those `fit` returns. */
  params(state: S): P
  /** What a state has to report, by fit channel name (a channel with nothing to say yet is left out or undefined). */
  observe(state: S): Readonly<Record<string, number | boolean | Value | undefined>>
  /** The key the steps draw from, when it is not the one the fit derives from the estimator's name. */
  readonly key?: Key
  /** The step budget (default 10,000). */
  readonly maxSteps?: number
}

/** How an estimator's fit is stepped. */
export interface Stepping<H, P, S> {
  /** Set the loop up over the data, deriving every key from `options` as `fit` does. */
  open(data: LearnData, hyper: H, options: FitOptions): SteppedLoop<S, P>
  /** What a number channel is, by name, where it is one of the known quantities (the objective, a change and so on). */
  readonly quantities?: Readonly<Record<string, MetricQuantity>>
  /** Paths of the session's contract in place of the kind's, such as the embedding of a table that has no features. */
  contract?(loop: SteppedLoop<S, P>): Contract<S, string>
}

/**
 * A one-call estimator that can also be stepped: everything {@link ObservableDirectEstimator} has, with the `method`
 * and `session` of the loop its fit runs. `session(data).advance()` ends at the parameters `fit(data)` returns.
 */
export interface SteppedEstimator<
  H extends Hyper,
  P extends Json,
  V extends Verbs & FittedFacts,
  A,
  F,
  Q,
  FC = NoChannels,
  C = NoChannels,
  O = never,
> extends Omit<
    ObservableDirectEstimator<H, DirectValue<P, V>, A, F, Q, FC, C, O>,
    'with' | 'withObservables' | 'method' | 'session'
  > {
  /** The method of the fit on a dataset, with the keys a fit given no options would use. */
  method(data: LearnData): Method<unknown, Config, string>
  /** A session of the fit on a dataset, with the fitted value at any reached step. */
  session(data: LearnData, options?: IterativeSessionOptions): IterativeSession<unknown, P, V, string>
  /** The same estimator with these channels switched on and every other off: a new model. */
  withObservables<
    const U extends ChannelChoices<F & StandardChannels> = NoChannels,
    const W extends ChannelChoices<Q & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, F & StandardChannels>
    readonly predict?: WrittenChoices<W, Q & StandardChannels>
  }): SteppedEstimator<H, P, V, A, F, Q, U, W, O>
  /** The same estimator with other hyperparameters. */
  with(changes: Readonly<Record<string, unknown>>): SteppedEstimator<H, P, V, A, F, Q, FC, C, O>
}

/**
 * A loop whose initial state and steps are timed, each under its own label, on the `timing` channel of a fit that runs
 * it. With timing off the span runs the computation and nothing else.
 *
 * @param algorithm - The loop.
 * @param span - The span of the fit, `report.span`.
 * @returns The same loop, timed.
 * @example
 * ```ts
 * import { timedSteps } from 'omai-engine/estimator'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const labels = []
 * const span = (label, compute) => (labels.push(label), compute())
 * const count = { name: 'count', config: {}, init: () => 0, step: (n) => n + 1 }
 * runAlgorithm(timedSteps(count, span), { maxSteps: 2 })
 * const seen = labels
 * seen // => ['init', 'step', 'step']
 * ```
 */
export function timedSteps<S>(algorithm: Algorithm<S>, span: Span): Algorithm<S> {
  return {
    ...algorithm,
    init: (key, watching) => span('init', () => algorithm.init(key, watching)),
    step: (state, ctx) => span('step', () => algorithm.step(state, ctx)),
  }
}

// A channel is recorded by the loop under its own name; the base puts `solver/` back on a solver's.
const nativeName = (name: string): string => name.replace(/^solver\//, '')

/**
 * A one-call estimator that can be stepped: {@link observableEstimator} for its `fit`, and the observable base over its
 * loop for `method` and `session`.
 *
 * @param p - The particular of the one-call estimator.
 * @param stepping - How its fit is stepped.
 * @param hyper - The hyperparameters (default the particular's defaults).
 * @param choices - The channels switched on (default none).
 * @returns The estimator.
 * @throws OmaiError with code `value` when the loop reports a name that is not a fit channel.
 * @index function Give a one-call estimator that iterates a session of its loop.
 * @example
 * ```ts
 * import { steppedEstimator } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * import { stepChannel, valueTypes } from 'omai-engine/trace'
 * // Halve a number until it is below one.
 * const halve = { name: 'halve', config: {}, init: () => 8, step: (s) => s / 2, done: (s) => (s < 1 ? 'converged' : undefined) }
 * const halving = steppedEstimator(
 *   {
 *     name: 'halving', kind: 'regressor', defaults: {},
 *     channels: { fit: { 'solver/value': stepChannel('the number left', valueTypes.real()) }, predict: {} },
 *     fit: () => ({ value: 0.5 }),
 *     chain: (p) => (x, step) => ({ answers: { predicted: step('predicted', () => full([1], p.value)) }, channels: {} }),
 *     verbs: (_p, _h, chain) => ({ predict: (x) => chain(x).answers.predicted() }),
 *   },
 *   { open: () => ({ algorithm: halve, params: (value) => ({ value }), observe: (value) => ({ 'solver/value': value }) }) },
 * )
 * const s = halving.session({ x: [0] })
 * s.advance()
 * const reached = [s.t, s.fittedAt(s.t).params.value]
 * reached // => [4, 0.5]
 * ```
 */
export function steppedEstimator<H extends Hyper, P extends Json, V extends Verbs & FittedFacts, A, F, Q, S, O = never>(
  p: DirectParticular<H, P, V, A, F, Q, O>,
  stepping: Stepping<H, P, S>,
  hyper: H = p.defaults,
  choices: { readonly fit?: ChannelChoices<F>; readonly predict?: ChannelChoices<Q> } = {},
): SteppedEstimator<H, P, V, A, F, Q, NoChannels, NoChannels, O> {
  const direct = observableEstimator(p, hyper, choices)
  const sources = channelSources(p.channels.fit)
  const declared = Object.entries(sources) as [string, (typeof sources)[keyof typeof sources]][]
  const metrics: Record<string, TraceSchema['metrics'][string]> = {}
  const tensors: Record<string, TraceSchema['tensors'][string]> = {}
  for (const [name, source] of declared) {
    const { description } = source
    if (source.kind === 'scalar') {
      const quantity = stepping.quantities?.[name]
      metrics[nativeName(name)] = {
        description,
        ...(source.direction === undefined ? {} : { direction: source.direction }),
        ...(quantity === undefined ? {} : { quantity }),
      }
    } else if (source.kind === 'tensor') {
      const { role, shape } = source as TensorSource
      tensors[nativeName(name)] = { role, description, ...(shape === undefined ? {} : { shape }) }
    }
  }
  const schema = channels({ metrics, tensors })
  // A step's inner fits write nothing on the session's tape: a checkpoint of theirs would be taken for the session's own
  // when it seeks or forks.
  const silent = openRun({}, { name: p.name, seed: null, config: {} })

  const observing = (loop: SteppedLoop<S, P>): Algorithm<S> => ({
    serialise: stateToJson,
    deserialise: (json) => stateFromJson(json) as S,
    ...loop.algorithm,
    step: (state, ctx) => loop.algorithm.step(state, { ...ctx, run: silent }),
    schema,
    observe: (state) => {
      const numbers: Record<string, number> = {}
      const values: Record<string, { role: TensorSource['role']; value: Value }> = {}
      for (const [name, value] of Object.entries(loop.observe(state))) {
        if (value === undefined) continue
        const metric = metrics[nativeName(name)]
        const tensor = tensors[nativeName(name)]
        if (metric !== undefined) numbers[nativeName(name)] = Number(value)
        else if (tensor !== undefined) values[nativeName(name)] = { role: tensor.role, value: value as Value }
        else throw new OmaiError('value', `${p.name}: the loop reports '${name}', which is not a fit channel`)
      }
      return { metrics: numbers, tensors: values }
    },
  })

  const live = (loop: SteppedLoop<S, P>) => {
    const contract = stepping.contract?.(loop)
    return observable<H, S, P, V, string, A, F, Q, NoChannels, NoChannels, O>(
      {
        name: p.name,
        kind: p.kind,
        defaults: hyper,
        channels: p.channels,
        algorithm: () => observing(loop),
        params: (state) => loop.params(state),
        chain: p.chain,
        verbs: (params, h, chain) => withDefaultScore(p.kind, p.verbs(params, h, chain)),
        ...(contract === undefined ? {} : { contract: () => contract }),
        maxSteps: () => loop.maxSteps ?? 10_000,
      },
      hyper,
      choices,
    )
  }

  return {
    ...direct,
    withObservables: (next: object) => steppedEstimator(p, stepping, hyper, next),
    with: (changes: Readonly<Record<string, unknown>>) =>
      steppedEstimator(p, stepping, estimatorOptions(p.name, hyper, changes, p.update), choices),
    method: (data: LearnData) => live(stepping.open(data, hyper, {})).method(data),
    session: (data: LearnData, options: IterativeSessionOptions = {}) => {
      // The fits inside a session's steps are the session's business: they are not put under the caller's run.
      const { logs: _logs, parent: _parent, ...rest } = fitOptionsOf(options)
      const loop = stepping.open(data, hyper, rest)
      return live(loop).session(data, { ...options, key: loop.key ?? resolveKey(options, p.name) })
    },
  } as unknown as SteppedEstimator<H, P, V, A, F, Q, NoChannels, NoChannels, O>
}
