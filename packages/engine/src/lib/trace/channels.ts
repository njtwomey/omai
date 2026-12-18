/**
 * Typed channels over the log contract: what a model reports, declared once as a `ChannelTable`, switched on by name.
 * From a table come the contract's sources (a number is a scalar path, a tensor a tensor path, anything else a message),
 * the catalogue (`channelInfo`), the writer an algorithm logs through (nothing is computed for a path nobody asked for),
 * the subscription a choice of channels stands for, and the reader that gives a channel back from a tape with its
 * declared type, checked. This is not a second log: it is the log contract with a type on each path.
 *
 * @index structure Typed, opt-in channels: declare, switch on, read back.
 */

import { type Json, type MetricDirection, OmaiError } from '../base/index.ts'
import { cast, type DType, fromStorage, isTensor, type Tensor } from '../tensor/index.ts'
import {
  contractSchema,
  Log,
  type LogSpec,
  type MessageSource,
  matchesPath,
  message,
  type ScalarSource,
  type Subscription,
  scalar,
  type TensorSource,
  tensor,
} from './contract.ts'
import type { Run, TensorEvent, TensorRole } from './events.ts'
import { asMessage, type LogContext } from './logging.ts'
import { messages, metricSeries, tensorSeries } from './query.ts'
import { channels, type MetricQuantity, type TraceSchema } from './schema.ts'
import { stateFromJson, stateToJson } from './serialise.ts'
import {
  type ChannelDecl,
  type ChannelTable,
  type Stepped,
  stepChannel,
  type ValueType,
  valueProblem,
  valueTypes,
  type Written,
} from './shapes.ts'
import type { TimingChoice, TimingSpan } from './timing.ts'

/** When a channel is written: a model while fitting or predicting, an agent while learning or choosing an action. */
export type ChannelPhase = 'fit' | 'predict' | 'learn' | 'act'

/** One channel as a model lists it: the name, and what there is to know about it. */
export interface ChannelInfo<N extends string = string, W extends 'once' | 'perStep' = 'once' | 'perStep'> {
  readonly name: N
  readonly phase: ChannelPhase
  /** `perStep`: written at many steps and read back as a series; `once`: one value. */
  readonly written: W
  readonly description: string
  /** The type of one written value: dtype, named dimensions, fields. Plain data. */
  readonly type: ValueType
  /** When only some configurations write it: which. */
  readonly when?: string
}

/** The channels of one phase by name, from the interface `V` of what each is read as. */
export type ChannelIndex<V> = {
  readonly [N in keyof V & string]: ChannelInfo<N, V[N] extends Stepped<unknown> ? 'perStep' : 'once'>
}

/**
 * The channels every model has, beside its own, on the fit and on a query.
 */
export interface StandardChannels {
  /** The spans measured: label, start and duration. Only with a clock, so `'all'` does not switch it on. */
  readonly timing: Stepped<readonly TimingSpan[]>
}

/**
 * The declarations of {@link StandardChannels}.
 *
 * @example
 * ```ts
 * import { standardChannels } from 'omai-engine/trace'
 * standardChannels.timing.written // => 'perStep'
 * ```
 */
export const standardChannels: ChannelTable<StandardChannels> = {
  timing: stepChannel(
    'what was timed, when it started and how long it took, in milliseconds of the clock given',
    valueTypes.record({
      label: valueTypes.text('what was timed'),
      start: valueTypes.real('the clock at the start'),
      duration: valueTypes.real('milliseconds taken'),
    }),
  ),
}

/** A choice for one channel: on or off, and for a series a `Log` to thin it. */
export type ChannelChoice<T> = T extends Stepped<unknown> ? boolean | LogSpec : boolean

/**
 * Which channels of one phase to record: a choice per name, or `'all'`. Nothing is recorded for a name left out.
 * `timing` takes its clock, and `'all'` leaves it off.
 */
export type ChannelChoices<V> =
  | 'all'
  | { readonly [N in keyof V]?: N extends 'timing' ? false | TimingChoice : ChannelChoice<V[N]> }

/** The intersection that makes a name outside `V` a compile error in an inferred choice. */
export type NoOtherNames<S, V> = S extends object ? Readonly<Record<Exclude<keyof S, keyof V>, never>> : unknown

/**
 * A choice as `withObservables` takes it: what was written (`S`), with no name outside the table (`V`). The table's own
 * choices are intersected in so that an editor lists every name as it is typed; without them it offers nothing. They are
 * left out when `S` is `'all'`, or the editor would offer the methods of a string.
 */
export type WrittenChoices<S, V> = S &
  (S extends string ? unknown : Exclude<ChannelChoices<V>, string> & NoOtherNames<S, V>)

/**
 * The channels a choice `S` puts on a result: those switched on with their types, those off absent, and those whose
 * switch is only known at run time (a `boolean`) possibly `undefined`.
 */
export type Chosen<V, S> = [S] extends ['all']
  ? Omit<V, 'timing'>
  : {
      readonly [N in keyof V as N extends keyof S
        ? [S[N]] extends [false | undefined]
          ? never
          : N
        : never]: N extends keyof S ? ([S[N]] extends [true | LogSpec | TimingChoice] ? V[N] : V[N] | undefined) : never
    }

const entries = <V>(table: ChannelTable<V>): readonly (readonly [string, ChannelDecl])[] =>
  Object.entries(table as Readonly<Record<string, ChannelDecl>>)

/**
 * The channels of a table listed by name: phase, how often, description and type of each.
 *
 * @param phase - When these channels are written.
 * @param table - The channels.
 * @returns One entry per channel under its name, plain data, in the order the table declares them.
 * @example
 * ```ts
 * import { channelInfo, onceChannel, valueTypes } from 'omai-engine/trace'
 * const table = { 'query/leaf': onceChannel('the leaf of each query', valueTypes.int32(['queries'])) }
 * Object.keys(channelInfo('predict', table)) // => ['query/leaf']
 * ```
 */
export function channelInfo<V>(phase: ChannelPhase, table: ChannelTable<V>): ChannelIndex<V> {
  return Object.fromEntries(
    entries(table).map(([name, d]) => [
      name,
      {
        name,
        phase,
        written: d.written,
        description: d.description,
        type: d.type,
        ...(d.when === undefined ? {} : { when: d.when }),
      },
    ]),
  ) as unknown as ChannelIndex<V>
}

// What a number says beside its description: its unit, direction and quantity.
const measured = (
  d: ChannelDecl,
): { readonly unit?: string; readonly direction?: MetricDirection; readonly quantity?: MetricQuantity } => ({
  ...(d.unit === undefined ? {} : { unit: d.unit }),
  ...(d.direction === undefined ? {} : { direction: d.direction }),
  ...(d.quantity === undefined ? {} : { quantity: d.quantity }),
})

const sourceOf = (d: ChannelDecl): ScalarSource | TensorSource | MessageSource => {
  const { type, description } = d
  const own = { description, declared: d }
  const role = d.role ?? 'output'
  if (type.kind === 'number' || type.kind === 'boolean') return scalar({ ...own, ...measured(d) })
  if (type.kind === 'tensor') return tensor({ ...own, role, shape: type.dims })
  // A map of tensors is written one path per name, under a pattern (`gibbs/value/*`).
  if (type.kind === 'map' && type.of.kind === 'tensor') return tensor({ ...own, role, shape: type.of.dims })
  // And a map of numbers one metric per name (`svi/diag/*`).
  if (type.kind === 'map' && (type.of.kind === 'number' || type.of.kind === 'boolean'))
    return scalar({ ...own, ...measured(d) })
  const fields = type.kind === 'record' ? type.fields : type.kind === 'either' ? type.whenFalse.fields : undefined
  const payload =
    fields === undefined
      ? undefined
      : Object.fromEntries(
          Object.entries(fields).map(([field, of]) => [field, 'description' in of ? of.description : '']),
        )
  return message({ ...own, ...(payload === undefined ? {} : { payload }) })
}

/** The contract entries of a channel table: each is a source that holds for a method of any state. */
export type ChannelSources<K extends string> = Readonly<Record<K, ScalarSource | TensorSource | MessageSource>>

/**
 * What a contract says of a path beyond the channel: the role of a tensor, the shape it declares where the log holds
 * the values flat, the payload of a message and the quantity a number is.
 */
export interface SourceOverride {
  readonly role?: TensorRole
  readonly quantity?: MetricQuantity
  readonly shape?: readonly (number | string)[]
  readonly payload?: Readonly<Record<string, string>>
}

/**
 * The contract paths of a channel table, to spread into a method's contract: a number or flag is a scalar path, a
 * tensor a tensor path, anything else a message path with its fields as the payload.
 *
 * @param table - The channels.
 * @param declared - What the contract says of some paths instead of what follows from their types.
 * @returns The sources by path.
 * @example
 * ```ts
 * import { channelSources, stepChannel, valueTypes } from 'omai-engine/trace'
 * channelSources({ 'tree/leaves': stepChannel('leaves so far', valueTypes.integer()) })['tree/leaves'].kind // => 'scalar'
 * ```
 */
export function channelSources<V>(
  table: ChannelTable<V>,
  declared: { readonly [N in keyof V]?: SourceOverride } = {},
): ChannelSources<keyof V & string> {
  const said = declared as Readonly<Record<string, SourceOverride | undefined>>
  return Object.fromEntries(
    entries(table).map(([name, d]) => [name, { ...sourceOf(d), ...said[name] }]),
  ) as ChannelSources<keyof V & string>
}

/**
 * The trace schema of a channel table: what an algorithm declares in its run event, derived from its typed channels so
 * that it is written once. A number or flag is a metric (with its unit, direction and quantity), a tensor a tensor
 * channel (with its role and its axes as the shape), anything else a message (with its fields as the payload). This is
 * the one place a table becomes a schema; an algorithm sets `schema: channelSchema(TABLE)`.
 *
 * @param table - The channels, by the names the algorithm writes.
 * @param options - Channels this configuration does not write (`omit`), and whether it emits episodes and frames.
 * @returns The schema, in the order of the table.
 * @example
 * ```ts
 * import { channelSchema, stepChannels, withRole } from 'omai-engine/trace'
 * const table = {
 *   gap: stepChannels.real('the duality gap', 'lower', 'gap'),
 *   alphas: withRole('param', stepChannels.float64('the dual variables', 'variables')),
 * }
 * channelSchema(table).metrics.gap // => { description: 'the duality gap', direction: 'lower', quantity: 'gap' }
 * channelSchema(table).tensors.alphas // => { role: 'param', description: 'the dual variables', shape: ['variables'] }
 * Object.keys(channelSchema(table, { omit: ['alphas'] }).tensors) // => []
 * ```
 */
export function channelSchema<T extends object>(
  table: T,
  options: {
    readonly omit?: readonly (keyof T & string)[]
    readonly episodes?: boolean
    readonly frames?: boolean
  } = {},
): TraceSchema {
  const omit = options.omit ?? []
  const kept = Object.fromEntries(
    entries(table as ChannelTable<unknown>).filter(([name]) => !omit.includes(name as keyof T & string)),
  )
  const schema = contractSchema(channelSources(kept as ChannelTable<Readonly<Record<string, unknown>>>))
  return channels({
    metrics: schema.metrics,
    tensors: schema.tensors,
    messages: schema.messages,
    episodes: options.episodes ?? false,
    frames: options.frames ?? false,
  })
}

/** A table of channels under a prefix: what {@link prefixChannels} returns. */
export type PrefixedTable<P extends string, T> = { readonly [N in keyof T & string as `${P}/${N}`]: T[N] }

/** The channels of `V` under a prefix: `PrefixedChannels<'solver', { gap: RealSteps }>` is `{ 'solver/gap': RealSteps }`. */
export type PrefixedChannels<P extends string, V> = { readonly [N in keyof V & string as `${P}/${N}`]: V[N] }

/**
 * A table under a prefix: what an estimator reports of the algorithm it runs, which the iterative base records under
 * `solver/`. The estimator spreads it into its own table, so the solver's channels are declared once, by the solver.
 *
 * @param prefix - The prefix, without the slash.
 * @param table - The channels.
 * @returns The same declarations, under `prefix/name`.
 * @example
 * ```ts
 * import { prefixChannels, stepChannels } from 'omai-engine/trace'
 * Object.keys(prefixChannels('solver', { gap: stepChannels.real('the duality gap') })) // => ['solver/gap']
 * ```
 */
export function prefixChannels<P extends string, T extends object>(prefix: P, table: T): PrefixedTable<P, T> {
  return Object.fromEntries(
    entries(table as ChannelTable<unknown>).map(([name, d]) => [`${prefix}/${name}`, d]),
  ) as PrefixedTable<P, T>
}

/**
 * The value of a channel as the log holds it: a number, flag or tensor as it is, anything else as JSON with its tensors
 * (and non-finite numbers) encoded.
 *
 * @param type - The channel's value type.
 * @param value - The value.
 * @returns What to log.
 * @example
 * ```ts
 * import { logged, valueTypes } from 'omai-engine/trace'
 * logged(valueTypes.record({ x: valueTypes.real() }), { x: Number.NaN }) // => { x: { $number: 'nan' } }
 * ```
 */
export function logged(type: ValueType, value: unknown): number | boolean | Tensor | Json {
  if (type.kind === 'number' || type.kind === 'boolean') return value as number | boolean
  if (type.kind === 'tensor') return value as Tensor
  return stateToJson(value)
}

/** Writes channels of a table into a log context. */
export type ChannelWriter<V> = <N extends keyof V & string>(name: N, value: () => Written<V[N]>) => void

/**
 * The writer of a table into a log context: `write(name, value)` calls `value` only when the path is subscribed and due,
 * so a channel that is off costs one lookup. The name and the value's shape are checked by the compiler. A family (a
 * map under a name ending in `*`) is written one path per name of the map.
 *
 * @param ctx - The log context of the step.
 * @param table - The channels.
 * @returns The writer.
 * @example
 * ```ts
 * import { channelWriter, defaultLogContext, recorder, startRun, stepChannel, valueTypes } from 'omai-engine/trace'
 * const rec = recorder()
 * const ctx = defaultLogContext(startRun(rec, { name: 'x', seed: 0, config: {} }), 0)
 * channelWriter(ctx, { 'a/n': stepChannel('a count', valueTypes.integer()) })('a/n', () => 3)
 * rec.events.at(-1)?.type // => 'metric'
 * ```
 */
export function channelWriter<V>(ctx: Pick<LogContext, 'wants' | 'log'>, table: ChannelTable<V>): ChannelWriter<V> {
  const declared = table as Readonly<Record<string, ChannelDecl>>
  return (name, value) => {
    if (!ctx.wants(name)) return
    const d = declared[name]
    if (d === undefined) return
    // A message channel says so: a log with no contract would otherwise read a number as a metric.
    const isMessage = sourceOf(d).kind === 'message'
    const put = (path: string, type: ValueType, v: unknown): void => {
      const out = logged(type, v)
      ctx.log(path, isMessage ? asMessage(out as Json) : out)
    }
    if (d.type.kind !== 'map' || !name.endsWith('*')) {
      put(name, d.type, value())
      return
    }
    // A family is one path per name of the map, as the reader gathers it.
    const under = name.slice(0, -1)
    for (const [key, v] of Object.entries(value() as Readonly<Record<string, unknown>>))
      if (ctx.wants(under + key)) put(under + key, d.type.of, v)
  }
}

/**
 * The names a choice switches on, with the `Log` of each. Values are always kept in full.
 *
 * @param table - The channels.
 * @param choices - The choice (`undefined`: nothing).
 * @param who - The model, for messages.
 * @returns The subscription of the channels switched on.
 * @throws OmaiError with code `value` for a name the table does not have.
 * @example
 * ```ts
 * import { channelLogs, onceChannel, valueTypes } from 'omai-engine/trace'
 * const table = { 'query/leaf': onceChannel('the leaf', valueTypes.int32(['queries'])) }
 * Object.keys(channelLogs(table, 'all', 'tree')) // => ['query/leaf']
 * Object.keys(channelLogs(table, { 'query/leaf': false }, 'tree')) // => []
 * ```
 */
export function channelLogs<V>(
  table: ChannelTable<V>,
  choices: ChannelChoices<V> | undefined,
  who: string,
): Readonly<Record<string, LogSpec>> {
  const out: Record<string, LogSpec> = {}
  if (choices === undefined) return out
  const names = entries(table).map(([name]) => name)
  if (choices !== 'all') {
    const unknown = Object.keys(choices).find((name) => !names.includes(name))
    if (unknown !== undefined)
      throw new OmaiError(
        'value',
        `${who}: no channel '${unknown}' (there ${names.length === 1 ? 'is' : 'are'} ${names.join(', ')})`,
      )
  }
  for (const name of names) {
    if (name === 'timing') continue
    const choice = choices === 'all' ? true : (choices as Readonly<Record<string, boolean | LogSpec | undefined>>)[name]
    if (choice === undefined || choice === false) continue
    out[name] = choice === true ? Log({ detail: 'full' }) : { ...choice, detail: 'full' }
  }
  const timing = names.includes('timing') ? timingOf(choices as ChannelChoices<StandardChannels>, who) : undefined
  if (timing !== undefined) {
    const { clock: _clock, ...thinned } = timing
    out['timing'] = Log({ ...thinned, detail: 'full' })
  }
  return out
}

/**
 * The timing switch of a choice, if it is on.
 *
 * @param choices - The choice of a phase.
 * @param who - The model, for messages.
 * @returns The clock and thinning, or `undefined` when timing is off (as it is under `'all'`).
 * @throws OmaiError with code `value` when `timing` is switched on with no clock.
 * @example
 * ```ts
 * import { timingOf } from 'omai-engine/trace'
 * ;[timingOf({ timing: { clock: () => 0 } }, 'm')?.clock(), timingOf('all', 'm')] // => [0, undefined]
 * ```
 */
export function timingOf(choices: ChannelChoices<StandardChannels> | undefined, who: string): TimingChoice | undefined {
  if (choices === undefined || choices === 'all') return undefined
  const choice: unknown = choices.timing
  if (choice === undefined || choice === false) return undefined
  if (typeof (choice as Partial<TimingChoice> | null)?.clock !== 'function')
    throw new OmaiError('value', `${who}: timing needs a clock: { timing: { clock } }`)
  return choice as TimingChoice
}

/**
 * Whether a subscription asks for a path: what tells a channel that was never written from one that was not recorded.
 *
 * @param logs - A subscription.
 * @param path - The path.
 * @returns `true` for `all`, `defaults` and a map with the path or a pattern over it.
 * @example
 * ```ts
 * import { asksFor, Log } from 'omai-engine/trace'
 * ;[asksFor({ 'tree/*': Log() }, 'tree/leaves'), asksFor('off', 'tree/leaves')] // => [true, false]
 * ```
 */
export function asksFor(logs: Subscription, path: string): boolean {
  if (typeof logs === 'string') return logs !== 'off'
  return Object.keys(logs).some((key) => matchesPath(key, path))
}

function tensorOf(values: readonly number[], shape: readonly number[], dtype: DType, name: string): Tensor {
  if (dtype === 'float64') return fromStorage(Float64Array.from(values), [...shape], 'float64') as Tensor
  if (!values.every(Number.isInteger))
    throw new OmaiError('schema', `${name}: the tape holds a ${dtype} that is not whole`)
  if (dtype === 'int32') return fromStorage(Int32Array.from(values), [...shape], 'int32') as unknown as Tensor
  if (dtype === 'bool') return fromStorage(Uint8Array.from(values), [...shape], 'bool') as unknown as Tensor
  return fromStorage(Float32Array.from(values), [...shape], 'float32') as unknown as Tensor
}

/** The tensor of an event, as it was recorded in full. */
function tensorAt(e: TensorEvent, dtype: DType): Tensor {
  if (isTensor(e.values)) return e.values.dtype === dtype ? e.values : (cast(e.values, dtype) as Tensor)
  if (e.values === undefined || e.indices !== undefined)
    throw new OmaiError(
      'value',
      `${e.name}: the tape holds a summary, not the values; ask for it with Log({ detail: 'full' })`,
    )
  return tensorOf(e.values, e.shape, dtype, e.name)
}

/** The tensors written under a pattern, gathered step by step under the part of each path that `*` matched. */
function recordedByName(
  run: Run,
  pattern: string,
  type: ValueType,
  root: string | undefined,
): { readonly steps: readonly number[]; readonly values: readonly unknown[] } {
  const numbers = type.kind === 'number' || type.kind === 'boolean'
  const dtype = type.kind === 'tensor' ? type.dtype : 'float64'
  const prefix = pattern.slice(0, pattern.indexOf('*'))
  const steps: number[] = []
  const values: Record<string, unknown>[] = []
  for (const e of run.events) {
    if ((e.type !== 'metric' && e.type !== 'tensor') || (e.type === 'metric') !== numbers) continue
    if ((root !== undefined && e.runId !== root) || !matchesPath(pattern, e.name)) continue
    if (steps.at(-1) !== e.step) {
      steps.push(e.step)
      values.push({})
    }
    const value = e.type === 'tensor' ? tensorAt(e, dtype) : type.kind === 'boolean' ? e.value !== 0 : e.value
    ;(values.at(-1) as Record<string, unknown>)[e.name.slice(prefix.length)] = value
  }
  return { steps, values }
}

/** The values a channel's path holds on a run, each with its step. */
function recorded(
  run: Run,
  name: string,
  type: ValueType,
): { readonly steps: readonly number[]; readonly values: readonly unknown[] } {
  const root = run.events.find((e) => e.type === 'run')?.runId
  if (type.kind === 'map') return recordedByName(run, name, type.of, root)
  if (type.kind === 'number' || type.kind === 'boolean') {
    const series = metricSeries(run, name, root)
    return { steps: series.steps, values: type.kind === 'number' ? series.values : series.values.map((v) => v !== 0) }
  }
  if (type.kind === 'tensor') {
    const events = tensorSeries(run, name, root)
    return {
      steps: events.map((e) => e.step),
      values: events.map((e) => tensorAt(e, type.dtype)),
    }
  }
  const events = messages(run, name).filter((e) => e.runId === root)
  return {
    steps: events.map((e) => e.step),
    values: events.map((e) => stateFromJson(e.payload)),
  }
}

/**
 * A channel read from a tape with its declared type: a `Stepped` series, or the last value written. Every value is
 * checked against the declaration, so a tape loaded from JSON comes back as the types say or not at all.
 *
 * @param run - The tape of a fit or of a query.
 * @param table - The channels.
 * @param name - The channel.
 * @returns The value.
 * @throws OmaiError with code `value` when a channel written once is not on the tape (or a tensor only as a summary),
 *   and `schema` when a value on the tape does not fit the declared type.
 * @example
 * ```ts
 * import { readChannel, recorder, startRun, stepChannel, valueTypes } from 'omai-engine/trace'
 * const rec = recorder()
 * startRun(rec, { name: 'x', seed: 0, config: {} }).metric(0, 'a/n', 3)
 * const table = { 'a/n': stepChannel('a count', valueTypes.integer()) }
 * readChannel<{ 'a/n': import('omai-engine/trace').Stepped<unknown> }, 'a/n'>(
 *   { schema: 'omai.run/1', events: rec.events },
 *   table,
 *   'a/n',
 * ).kind // => 'series'
 * ```
 */
export function readChannel<V, N extends keyof V & string>(run: Run, table: ChannelTable<V>, name: N): V[N] {
  const d = (table as Readonly<Record<string, ChannelDecl>>)[name]
  if (d === undefined) throw new OmaiError('value', `readChannel: no channel '${name}'`)
  const { steps, values } = recorded(run, name, d.type)
  for (const [i, v] of values.entries()) {
    const problem = valueProblem(d.type, v, `${name} at step ${steps[i]}`)
    if (problem !== undefined) throw new OmaiError('schema', problem)
  }
  if (d.written === 'once') {
    if (values.length === 0) throw new OmaiError('value', `${name}: the tape does not hold this channel`)
    return values[values.length - 1] as V[N]
  }
  const stacked =
    d.type.kind === 'number'
      ? tensorOf(values as number[], [values.length], d.type.dtype, name)
      : d.type.kind === 'boolean'
        ? tensorOf((values as boolean[]).map(Number), [values.length], 'bool', name)
        : values
  return {
    kind: 'series',
    steps: tensorOf(steps, [steps.length], 'int32', name),
    values: stacked,
  } as unknown as V[N]
}

/**
 * The record of the channels switched on, each read from the tape when first asked for and then kept.
 *
 * @param run - The tape.
 * @param table - The channels.
 * @param names - The channels switched on.
 * @param logs - The subscription the tape was recorded under: a channel it left out throws when read.
 * @returns An object with one field per name.
 * @example
 * ```ts
 * import { observedOn } from 'omai-engine/trace'
 * Object.keys(observedOn({ schema: 'omai.run/1', events: [] }, {}, [], 'all')) // => []
 * ```
 */
export function observedOn<V>(
  run: Run,
  table: ChannelTable<V>,
  names: readonly string[],
  logs: Subscription,
): Readonly<Record<string, unknown>> {
  const out: Record<string, unknown> = {}
  for (const name of names) {
    let value: unknown
    Object.defineProperty(out, name, {
      enumerable: true,
      get: () => {
        if (!asksFor(logs, name))
          throw new OmaiError(
            'value',
            `${name} is switched on, but this tape does not record it: a revived model has no fit, and logs given to a run leave out what they do not name`,
          )
        value ??= readChannel(run, table, name as keyof V & string)
        return value
      },
    })
  }
  return out
}
