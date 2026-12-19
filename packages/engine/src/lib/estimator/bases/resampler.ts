/**
 * The resampler protocol and its two bases. A resampler changes the rows of the training data (imbalanced-learn's
 * samplers) and is applied only while fitting; like every model it declares what it can report about how it chose them,
 * and `withObservables` switches some on. `defineResampler` makes one with nothing to report between the data and the
 * rows (`channels: NOTHING_TO_OBSERVE`), `observableResampler` one with channels.
 *
 * @index structure The resampler protocol and its bases, with typed channels.
 */

import type { Json } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { type Tensor, tensor, toArray, toFlat } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type Chosen,
  type Config,
  channelInfo,
  type Method,
  observedOn,
  type Run,
  type StandardChannels,
  standardChannels,
} from '../../trace/index.ts'
import type { AnyChannels, FitOptions, LearnData } from '../estimator.ts'
import { type OneCallFit, type OneCallSession, type OneCallState, oneCallMethod, oneCallSession } from './_one-call.ts'
import type { NothingToObserve } from './defined.ts'
import type { IterativeSessionOptions } from './iterative.ts'
import {
  type ChannelListing,
  type FitReport,
  NO_CHANNELS,
  type NoChannels,
  type ObservableFitOptions,
  type WrittenChoices,
} from './observable.ts'
import { fitChoice, fitTape } from './observed.ts'

/** The result of resampling: new rows and labels, and for each row the original row it copies (-1 if synthetic). */
export interface Resampled {
  readonly x: Tensor
  readonly y: Tensor
  readonly indices: Int32Array
  /**
   * For the interpolating SMOTE family: where each synthetic row (in order, after the kept rows) came from, the base row
   * and the neighbour it moved towards (rows of the input data) and the step, so `x = base + gap (neighbour - base)`.
   */
  readonly synthetic?: { readonly base: Int32Array; readonly neighbour: Int32Array; readonly gap: Float64Array }
}

/**
 * A resampler changes the rows of the training data. It is applied only while fitting: in a pipeline it resamples the
 * data passed to the next steps and is skipped when predicting.
 */
export interface Resampler {
  readonly name: string
  readonly kind: 'resampler'
  fitResample(data: LearnData, options?: FitOptions): Resampled
  /** What it can report while it resamples, by name. There is nothing to ask it afterwards. */
  readonly channels: AnyChannels
  /** The same resampler with these channels switched on and every other off: a new one. */
  withObservables(choices: { readonly fit?: 'all' | object }): Resampler
  /** The method of the resampling on a dataset: one step, as for a one-call estimator. */
  method(data: LearnData): Method<OneCallState, Config, string>
  /** A session of the resampling: one step, which is `fitResample`; `fittedAt(1)` is what it returns. */
  session(data: LearnData, options?: IterativeSessionOptions): OneCallSession<Resampled>
}

/**
 * Whether a value is a resampler.
 *
 * @param x - Any value.
 * @returns `true` for resamplers.
 * @example
 * ```ts
 * import { isResampler } from 'omai-engine/estimator'
 * import { randomUnderSampler } from 'omai-engine/learn/preprocessing'
 * isResampler(randomUnderSampler()) // => true
 * ```
 */
export function isResampler(x: unknown): x is Resampler {
  return typeof x === 'object' && x !== null && (x as Partial<Resampler>).kind === 'resampler'
}

/**
 * A resampler with observables: `F` is what it can report and `FC` the choice switched on. Its result also holds what
 * was switched on, and the tape.
 */
export interface ObservableResampler<F, FC = NoChannels> extends Resampler {
  readonly channels: ChannelListing<F & StandardChannels, NoChannels>
  withObservables<const U extends ChannelChoices<F & StandardChannels> = NoChannels>(choices: {
    readonly fit?: WrittenChoices<U, F & StandardChannels>
  }): ObservableResampler<F, U>
  fitResample(
    data: LearnData,
    options?: ObservableFitOptions<F, never>,
  ): Resampled & { readonly observed: Chosen<F & StandardChannels, FC>; readonly run: Run }
  session(
    data: LearnData,
    options?: IterativeSessionOptions,
  ): OneCallSession<Resampled & { readonly observed: Chosen<F & StandardChannels, FC>; readonly run: Run }>
}

// The rows of a resampling as plain JSON, the state of its session, and back.
function resampledJson(r: Resampled): Json {
  return {
    x: toArray(r.x) as Json,
    y: toFlat(r.y),
    indices: Array.from(r.indices),
    ...(r.synthetic === undefined
      ? {}
      : {
          synthetic: {
            base: Array.from(r.synthetic.base),
            neighbour: Array.from(r.synthetic.neighbour),
            gap: Array.from(r.synthetic.gap),
          },
        }),
  }
}

interface ResampledJson {
  readonly x: number[][]
  readonly y: number[]
  readonly indices: number[]
  readonly synthetic?: { readonly base: number[]; readonly neighbour: number[]; readonly gap: number[] }
}

function resampledOf(json: Json, like: { readonly x: Tensor; readonly y: Tensor } | undefined): Resampled {
  const j = json as unknown as ResampledJson
  const s = j.synthetic
  return {
    x: tensor(j.x, like === undefined ? {} : { dtype: like.x.dtype }),
    y: tensor(j.y, like === undefined ? {} : { dtype: like.y.dtype }),
    indices: Int32Array.from(j.indices),
    ...(s === undefined
      ? {}
      : {
          synthetic: {
            base: Int32Array.from(s.base),
            neighbour: Int32Array.from(s.neighbour),
            gap: Float64Array.from(s.gap),
          },
        }),
  }
}

/** What a resampler with channels declares. */
export interface ResamplerParticular<F> {
  readonly name: string
  readonly channels: ChannelTable<F>
  /** The new rows, reporting what the channels declare. */
  fitResample(data: LearnData, options: FitOptions, report: FitReport<F>): Resampled
}

/**
 * A resampler with typed, opt-in channels: `channels`, `withObservables` and, on its result, `observed` and `run`.
 * Nothing is recorded unless switched on.
 *
 * @param p - The particular: name, channel table and `fitResample`.
 * @param choices - The channels switched on (default none).
 * @returns The resampler.
 * @concept class-imbalance
 * @index function Build a resampler with typed, opt-in observables.
 * @example
 * ```ts
 * import { observableResampler } from 'omai-engine/estimator'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * import { onceChannel, valueTypes } from 'omai-engine/trace'
 * const firstTwo = observableResampler({
 *   name: 'first-two',
 *   channels: { rows: onceChannel('rows seen', valueTypes.integer()) },
 *   fitResample: (data, _options, report) => {
 *     report.at(0)('rows', () => 3)
 *     return { x: tensor([[0], [1]]), y: tensor([0, 1]), indices: Int32Array.of(0, 1) }
 *   },
 * })
 * const r = firstTwo.withObservables({ fit: { rows: true } }).fitResample({ x: [[0], [1], [2]], y: [0, 1, 1] })
 * r.observed.rows // => 3
 * toFlat(r.y) // => [0, 1]
 * ```
 */
export function observableResampler<F, FC = NoChannels>(
  p: ResamplerParticular<F>,
  choices: { readonly fit?: ChannelChoices<F> } = {},
): ObservableResampler<F, FC> {
  const table = { ...p.channels, ...standardChannels } as unknown as ChannelTable<F & StandardChannels>
  const chosen = fitChoice(table, choices.fit as ChannelChoices<F & StandardChannels> | undefined, p.name)
  const fitResample = (
    data: LearnData,
    options: FitOptions = {},
  ): Resampled & { readonly observed: unknown; readonly run: Run } => {
    const logs = options.logs ?? chosen.logs
    let made: Resampled | undefined
    const run = fitTape<F>(p.name, table, logs, chosen, options, (report, given) => {
      made = p.fitResample(data, given, report)
      return made
    })
    const observed = observedOn(run, table, chosen.names, chosen.readUnder(logs))
    return { ...(made as Resampled), observed, run }
  }
  // The dtypes of the rows a session rebuilds from its state are those the resampling returned.
  let like: Resampled | undefined
  const spec: OneCallFit<Resampled> = {
    name: p.name,
    kind: 'other',
    table: table as unknown as ChannelTable<StandardChannels>,
    defaults: chosen.logs,
    fit: (data, options) => {
      const value = fitResample(data, options)
      like = value
      return { value, params: resampledJson(value), run: value.run }
    },
    rebuild: (params, run) => ({
      ...resampledOf(params, like),
      observed: observedOn(run, table, chosen.names, chosen.readUnder(chosen.logs)),
      run,
    }),
  }
  return {
    name: p.name,
    kind: 'resampler',
    channels: { fit: channelInfo('fit', table), predict: channelInfo('predict', NO_CHANNELS) },
    withObservables: (next: object) => observableResampler(p, next),
    fitResample,
    method: (data: LearnData) =>
      oneCallMethod(spec, data, { key: resolveKey({}, p.name), logs: chosen.logs }, new WeakMap()),
    session: (data: LearnData, options: IterativeSessionOptions = {}) =>
      oneCallSession(spec, data, { ...options, key: resolveKey(options, p.name) }),
  } as unknown as ObservableResampler<F, FC>
}

/** A resampler with nothing to report between the data and the rows. */
export interface DefinedResamplerSpec {
  readonly name: string
  /** `NOTHING_TO_OBSERVE`: a resampler with channels is made with `observableResampler`. */
  readonly channels: NothingToObserve
  fitResample(data: LearnData, options: FitOptions): Resampled
}

/**
 * A resampler with nothing to observe: its result says all there is to say about it. It declares its channels, and
 * declares them empty.
 *
 * @param spec - Name, the declaration of nothing to observe, and `fitResample`.
 * @returns The resampler.
 * @concept class-imbalance
 * @index function Build a resampler with nothing to observe from a spec.
 * @example
 * ```ts
 * import { defineResampler, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const first = defineResampler({
 *   name: 'first',
 *   channels: NOTHING_TO_OBSERVE,
 *   fitResample: () => ({ x: tensor([[0]]), y: tensor([0]), indices: Int32Array.of(0) }),
 * })
 * toFlat(first.fitResample({ x: [[0], [1]], y: [0, 1] }).y) // => [0]
 * ```
 */
export function defineResampler(spec: DefinedResamplerSpec): ObservableResampler<NoChannels> {
  return observableResampler<NoChannels>({
    name: spec.name,
    channels: NO_CHANNELS,
    fitResample: (data, options) => spec.fitResample(data, options),
  })
}

/** A resampler made from options: it carries the options (`hyper`) and `with`, which makes it again from changed ones. */
export type ConfigurableResampler<R extends Resampler, H extends object> = R & {
  readonly hyper: H
  /** The same resampler made from these options over the current ones; the channels chosen stay chosen. */
  with(patch: Partial<H>): ConfigurableResampler<R, H>
}

/**
 * Make a resampler from its options and keep them: the result has `hyper` and `with` as every estimator has, and
 * `withObservables` keeps both.
 *
 * @param make - Builds the resampler from a full set of options.
 * @param hyper - The options.
 * @returns The resampler, with `hyper` and `with`.
 * @index function Give a resampler factory hyper and with.
 * @example
 * ```ts
 * import { configurableResampler, defineResampler, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const firstRows = (h: { readonly n: number }) =>
 *   defineResampler({
 *     name: 'first-rows',
 *     channels: NOTHING_TO_OBSERVE,
 *     fitResample: (data) => ({ x: tensor(data.x), y: tensor(data.y ?? []), indices: Int32Array.of(0) }),
 *   })
 * const r = configurableResampler(firstRows, { n: 1 })
 * r.with({ n: 2 }).hyper // => { n: 2 }
 * ```
 */
export function configurableResampler<R extends Resampler, H extends object>(
  make: (hyper: H) => R,
  hyper: H,
): ConfigurableResampler<R, H> {
  return keepOptions(make, hyper, make(hyper), undefined)
}

// The resampler with its options attached; `choices` are the channels switched on, carried over by `with`.
function keepOptions<R extends Resampler, H extends object>(
  make: (hyper: H) => R,
  hyper: H,
  made: Resampler,
  choices: { readonly fit?: 'all' | object } | undefined,
): ConfigurableResampler<R, H> {
  const out = {
    ...made,
    hyper,
    with: (patch: Partial<H>) => {
      const next = { ...hyper, ...patch }
      const fresh = make(next)
      return keepOptions(make, next, choices === undefined ? fresh : fresh.withObservables(choices), choices)
    },
    withObservables: (next: { readonly fit?: 'all' | object }) =>
      keepOptions(make, hyper, make(hyper).withObservables(next), next),
  }
  return out as unknown as ConfigurableResampler<R, H>
}
