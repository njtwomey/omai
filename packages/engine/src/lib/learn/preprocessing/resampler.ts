/**
 * The resampler protocol and its two bases. A resampler changes the rows of the training data (imbalanced-learn's
 * samplers) and is applied only while fitting; like every model it declares what it can report about how it chose them,
 * and `withObservables` switches some on. `defineResampler` makes one with nothing to report between the data and the
 * rows (`channels: NOTHING_TO_OBSERVE`), `observableResampler` one with channels.
 *
 * @index structure The resampler protocol and its bases, with typed channels.
 */

import { fitChoice, fitTape } from '../../estimator/bases/_observed.ts'
import type { NothingToObserve } from '../../estimator/bases/defined.ts'
import {
  type ChannelListing,
  type FitReport,
  NO_CHANNELS,
  type NoChannels,
  type ObservableFitOptions,
  type WrittenChoices,
} from '../../estimator/bases/observable.ts'
import type { AnyChannels, FitOptions, LearnData } from '../../estimator/estimator.ts'
import type { Tensor } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type Chosen,
  channelInfo,
  observedOn,
  type Run,
  type StandardChannels,
  standardChannels,
} from '../../trace/index.ts'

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
}

/**
 * Whether a value is a resampler.
 *
 * @param x - Any value.
 * @returns `true` for resamplers.
 * @example
 * ```ts
 * import { isResampler, randomUnderSampler } from 'omai-engine/learn/preprocessing'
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
 * import { observableResampler } from 'omai-engine/learn/preprocessing'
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
  return {
    name: p.name,
    kind: 'resampler',
    channels: { fit: channelInfo('fit', table), predict: channelInfo('predict', NO_CHANNELS) },
    withObservables: (next: object) => observableResampler(p, next),
    fitResample: (data: LearnData, options: FitOptions = {}) => {
      const logs = options.logs ?? chosen.logs
      let made: Resampled | undefined
      const run = fitTape<F>(p.name, table, logs, chosen, options, (report, given) => {
        made = p.fitResample(data, given, report)
        return made
      })
      const observed = observedOn(run, table, chosen.names, chosen.readUnder(logs))
      return { ...(made as Resampled), observed, run }
    },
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
 * import { NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { defineResampler } from 'omai-engine/learn/preprocessing'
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
