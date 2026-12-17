/**
 * Typed, opt-in channels on a plain `Algorithm`, one with no estimator or method around it. The algorithm is left as it
 * is: a `ChannelTable` beside it names what its run writes, and `observedRun` runs it with the chosen channels and gives
 * them back typed. The compiler holds the two to each other: the algorithm declares the names it writes in its type
 * (`Algorithm<S, keyof V>`), a table of other names does not compile against it, `ctx.log` of a name it does not
 * declare does not compile, and neither does an `observe` annotated `ObservationOf<V>` that reports one.
 *
 * @index structure Typed, opt-in channels on a plain algorithm.
 */

import type { Json } from '../base/index.ts'
import type { DType, Tensor, Value } from '../tensor/index.ts'
import { type Algorithm, type RunOptions, type RunResult, runAlgorithm } from './algorithm.ts'
import {
  type ChannelChoices,
  type ChannelSources,
  type Chosen,
  channelLogs,
  channelSources,
  observedOn,
  type WrittenChoices,
} from './channels.ts'
import { type Concrete, isPattern, matchesPath, resolve } from './contract.ts'
import type { TensorRole } from './events.ts'
import { gated, scheduler } from './logging.ts'
import { channelSelected, type TracePolicy, tracePolicy } from './policy.ts'
import type { ChannelTable, Written } from './shapes.ts'
import { recorder, tee } from './tracer.ts'

/** One tensor as `observe` reports it. */
interface ObservedTensor {
  readonly role: TensorRole
  readonly value: Value | ArrayLike<number>
  readonly shape?: readonly number[]
}

/** One value written to the channel `N`: a family of paths (`params.*`) is written a member at a time. */
type OneWrite<V, N extends keyof V> = N extends `${string}*${string}`
  ? Written<V[N]>[keyof Written<V[N]>]
  : Written<V[N]>

/** The name a value is written under: a family of paths stands for every path under it. */
type WrittenName<N> = Concrete<N & string>

/**
 * One entry of type `E` for each channel of `V` that is written a `W` at a time. A named channel may be left out; a
 * family is an index signature, which says nothing of the members that are left out (under
 * `exactOptionalPropertyTypes` an optional one would admit `undefined`, which no observation holds). The two are one
 * object type, not an intersection: a record whose names may all be left out is then refused when it shares none of
 * them, which is what catches a wrong name in an unannotated `observe`.
 */
type Named<V, W, E> = OneObject<
  {
    readonly [N in keyof V as [OneWrite<V, N>] extends [W]
      ? IsFamily<N> extends true
        ? never
        : WrittenName<N>
      : never]?: E
  } & {
    readonly [N in keyof V as [OneWrite<V, N>] extends [W]
      ? IsFamily<N> extends true
        ? WrittenName<N>
        : never
      : never]: E
  }
>

/** The members of an intersection as one object type. */
type OneObject<T> = { [N in keyof T]: T[N] }

/** Whether a name stands for many: a pattern, or `string` itself (a table whose names are not known). */
type IsFamily<N> = N extends `${string}*${string}` ? true : string extends N ? true : false

/** The message of a channel that holds neither a number nor a tensor, under the channel's name. */
type MessageOf<V> = {
  [N in keyof V]: [OneWrite<V, N>] extends [number | boolean | Tensor<DType>]
    ? never
    : { readonly kind: WrittenName<N>; readonly payload: OneWrite<V, N> }
}[keyof V]

/** The metrics of an observation of the channels `V`, for a record that is filled one name at a time. */
export type ObservedMetrics<V> = {
  -readonly [N in keyof NonNullable<ObservationOf<V>['metrics']>]: NonNullable<ObservationOf<V>['metrics']>[N]
}

/** One message of an observation of the channels `V`, for a list that is filled one message at a time. */
export type ObservedMessage<V> = NonNullable<ObservationOf<V>['messages']>[number]

/** The tensors of an observation of the channels `V`, for a record that is filled one name at a time. */
export type ObservedTensors<V> = {
  -readonly [N in keyof NonNullable<ObservationOf<V>['tensors']>]: NonNullable<ObservationOf<V>['tensors']>[N]
}

/**
 * What `observe` may report for the channels `V`: a number under `metrics`, a tensor (or plain numbers) under
 * `tensors`, anything else as a message of the channel's name with a payload of its type, with `from` and `to` when the
 * message travels an edge. A tensor's dtype is not checked, since most operations do not say theirs. A `frame` is a drawing of the step that no channel names, so any data.
 * Annotate the function that observes with it, so that a name the table lacks, or a number reported as a tensor, does
 * not compile. The annotation matters: TypeScript does not look for extra names in what an unannotated callback returns,
 * nor in what is spread into a literal.
 *
 * @example
 * ```ts
 * import type { CountSteps, ObservationOf } from 'omai-engine/trace'
 * const observe = (n: number): ObservationOf<{ count: CountSteps }> => ({ metrics: { count: n } })
 * observe(3).metrics // => { count: 3 }
 * ```
 */
export type ObservationOf<V> = {
  readonly metrics?: Named<V, number | boolean, number>
  readonly tensors?: Named<V, Tensor<DType>, ObservedTensor>
  readonly messages?: readonly (MessageOf<V> & {
    readonly payload: Json
    readonly from?: string
    readonly to?: string
  })[]
  readonly frame?: Json
}

/**
 * Nothing when a table's names are the names an algorithm declares, and otherwise a property no table has, so the call
 * does not compile and the error lists the names that are on one side only. An algorithm that declares no names (`string`)
 * fits no table. A family of paths is one name ending in `*` in a table (`params.*`), which covers the paths under it
 * that the algorithm declares as a template (`params.${string}`).
 *
 * @example
 * ```ts
 * import type { SameChannels } from 'omai-engine/trace'
 * type Fits = SameChannels<{ error: number }, 'error'> // unknown
 * type Differs = SameChannels<{ error: number }, 'loss'> // { namesOnOneSideOnly: 'error' | 'loss' }
 * ```
 */
export type SameChannels<V, K extends string> = [
  Exclude<Families<keyof V & string>, Families<K>>,
  Exclude<Families<K>, Families<keyof V & string>>,
] extends [never, never]
  ? unknown
  : {
      readonly namesOnOneSideOnly:
        | Exclude<Families<keyof V & string>, Families<K>>
        | Exclude<Families<K>, Families<keyof V & string>>
    }

/** Each name with its `*` read as any text. */
type Families<N extends string> = N extends string ? Concrete<N> : never

/** Every role a tensor can have: a chosen tensor is recorded whatever its role. */
const ROLES: readonly TensorRole[] = ['param', 'grad', 'state', 'activation', 'output']

/** The policy when the caller gives none: the chosen channels in full, and every metric for a caller who is recording. */
function chosenPolicy(names: readonly string[], recording: boolean): TracePolicy {
  // A name ending in `*` stands for every path under it, which a list of names cannot say.
  const selection = names.some(isPattern) ? true : names
  return tracePolicy({
    metrics: recording ? true : selection,
    tensors: selection,
    messages: selection,
    roles: ROLES,
    detail: 'full',
    maxTensorSize: Number.POSITIVE_INFINITY,
  })
}

/**
 * Run an algorithm with some of its channels switched on, and give them back typed.
 *
 * With nothing chosen this is `runAlgorithm`: no tracer is made and nothing is recorded or computed for the table.
 * With a `tracer` of the caller's, the caller's tape holds what it held without the table, and the chosen channels
 * beside it. With a `policy` too, that policy says what is recorded, and reading a chosen channel it leaves out throws.
 *
 * A chosen channel that the algorithm reports once, as its run ends (`conclude`: `tree/search` of a tree grower), is
 * written and read as a session writes it.
 *
 * @param algorithm - The algorithm. Its type declares the names it writes.
 * @param table - A type and a description for each of those names, no more and no fewer.
 * @param choices - The channels to record: `true` or a `Log` (to thin a series) by name, or `'all'`.
 * @param options - As for `runAlgorithm`, without a parent run. `conclude` is set for the chosen channels.
 * @returns The result of the run, and `observed` with one field per chosen channel, each read when first asked for.
 * @throws OmaiError with code `value` for a name the table does not have, and on reading a channel the caller's policy
 *   does not record.
 * @index function Run an algorithm with chosen channels, typed.
 * @example
 * ```ts
 * import { type Algorithm, type CountSteps, type ChannelTable, observedRun, stepChannels } from 'omai-engine/trace'
 * const count: Algorithm<number, 'n'> = {
 *   name: 'count', config: {}, init: () => 0,
 *   step: (s, ctx) => { ctx.log('n', s); return s + 1 },
 * }
 * const table: ChannelTable<{ n: CountSteps }> = { n: stepChannels.integer('the count') }
 * const out = observedRun(count, table, { n: true }, { maxSteps: 3 })
 * Array.from(out.observed.n.values.data) // => [0, 1, 2]
 * out.state // => 3
 * ```
 */
export function observedRun<S, K extends string, V, const U extends ChannelChoices<V>>(
  algorithm: Algorithm<S, K>,
  table: ChannelTable<V> & SameChannels<V, NoInfer<K>>,
  choices: WrittenChoices<U, V>,
  options: Omit<RunOptions, 'parent'>,
): RunResult<S> & { readonly observed: Chosen<V, U> } {
  const channels: ChannelTable<V> = table
  const out = recordedRun(algorithm, channels as ChannelTable<unknown>, choices as ChannelChoices<unknown>, options)
  return out as RunResult<S> & { readonly observed: Chosen<V, U> }
}

/**
 * {@link observedRun} without the types that hold a table to the algorithm: for a loop that writes the channels of
 * something it was handed (an agent) beside its own, and knows their types from there.
 *
 * With nothing chosen this is `runAlgorithm`. A child run (`parent`) writes into its parent's tape, so there is no tape
 * of its own to read: reading a chosen channel throws.
 *
 * @param algorithm - The algorithm, which writes the channels by name when its log context wants them.
 * @param table - The channels.
 * @param choices - The ones to record.
 * @param options - Those of `runAlgorithm`.
 * @returns The result of the run and the chosen channels, each read from the tape when first asked for.
 * @throws OmaiError with code `value` for a name the table does not have.
 * @example
 * ```ts
 * import { type Algorithm, recordedRun, stepChannel, valueTypes } from 'omai-engine/trace'
 * const count: Algorithm<number> = {
 *   name: 'count', config: {}, init: () => 0, step: (s, ctx) => { ctx.log('n', s); return s + 1 },
 * }
 * const out = recordedRun(count, { n: stepChannel('the count', valueTypes.integer()) }, 'all', { seed: 0, maxSteps: 3 })
 * Object.keys(out.observed) // => ['n']
 * ```
 */
export function recordedRun<S>(
  algorithm: Algorithm<S>,
  table: ChannelTable<unknown>,
  choices: ChannelChoices<unknown>,
  options: RunOptions,
): RunResult<S> & { readonly observed: Readonly<Record<string, unknown>> } {
  const logs = channelLogs(table, choices, algorithm.name)
  const names = Object.keys(logs)
  if (names.length === 0) return { ...runAlgorithm(algorithm, options), observed: {} }
  if (options.parent !== undefined) {
    const unread = observedOn({ schema: 'omai.run/1', events: [] }, table, names, 'off')
    return { ...runAlgorithm(algorithm, options), observed: unread }
  }
  const sources: ChannelSources<string> = channelSources(table)
  const policy = options.policy ?? chosenPolicy(names, options.tracer !== undefined)
  // The channels the policy records. Reading another throws, rather than giving an empty series.
  const recorded = names.filter((name) => {
    const kind = sources[name]?.kind
    if (kind !== 'tensor') return channelSelected(policy, { kind: kind === 'scalar' ? 'metric' : 'message', name })
    // A run's schema declares each tensor's role; a path logged through `ctx.log` alone is an output.
    return channelSelected(policy, { kind, name, role: algorithm.schema?.tensors[name]?.role ?? 'output' })
  })
  // The private tape holds only the chosen channels, each thinned as its `Log` says.
  const tape = recorder()
  const resolved = resolve(sources, logs)
  const own = gated(tape, resolved, scheduler(resolved))
  const tracer = options.tracer === undefined ? own : tee(options.tracer, own)
  // What the algorithm reports once, as the run ends: the chosen channels, and what the caller's own `conclude` asks.
  const asked = options.conclude
  const conclude = (path: string): boolean =>
    asked === true || (typeof asked === 'function' && asked(path)) || names.some((name) => matchesPath(name, path))
  const result = runAlgorithm(algorithm, { ...options, tracer, policy, conclude })
  const kept = Object.fromEntries(Object.entries(logs).filter(([name]) => recorded.includes(name)))
  return { ...result, observed: observedOn(tape.run(), table, names, kept) }
}
