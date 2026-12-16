/**
 * Typed, opt-in channels on a `Method`. A method already records what its `defaults` say; with a channel table it also
 * lists what a run can report, `withObservables` records the chosen channels beside the defaults, and `observed(run)`
 * reads them back with their types. With nothing chosen the method records what it did without the table.
 *
 * @index structure Observable method: typed channels switched on beside a method's defaults.
 */

import {
  type ChannelChoices,
  type ChannelIndex,
  type Chosen,
  channelInfo,
  channelLogs,
  observedOn,
  type WrittenChoices,
} from './channels.ts'
import { type Contract, type LogSpec, resolve, type Subscription } from './contract.ts'
import type { Run } from './events.ts'
import type { ChannelTable } from './shapes.ts'

/** The choice of nothing: the default of a method's `withObservables`. */
export type NoMethodChannels = Record<never, never>

/** What a method can report: its fit channels, those of a run. A method takes no query, so it has no predict channels. */
export interface MethodChannelListing<V> {
  /** What a run can report. */
  readonly fit: ChannelIndex<V>
  /** Always empty. */
  readonly predict: ChannelIndex<NoMethodChannels>
}

/**
 * A method `M` with typed channels `V`, those switched on being `C`: a session of it is a session of `M` that also
 * records `C`.
 */
export type ObservableMethod<M, V, C = NoMethodChannels> = M & {
  /** What a run can report, listed by phase and by name. */
  readonly channels: MethodChannelListing<V>
  /**
   * The same method with these channels recorded beside its defaults. The choice replaces the one before it. A session
   * given its own `logs` records what they say.
   */
  withObservables<const U extends ChannelChoices<V> = NoMethodChannels>(choices: {
    readonly fit?: WrittenChoices<U, V>
  }): ObservableMethod<M, V, U>
  /** The channels switched on, read from a run of this method, each when first asked for. */
  observed(run: Run): Chosen<V, C>
}

/** What of a method the channels are added to: its name, and the defaults its sessions record. */
interface Recording {
  readonly name: string
  readonly defaults?: unknown
}

/** Where a method with channels switched on keeps the defaults it had before, so a new choice starts from them. */
const OWN = Symbol('ownDefaults')

type Defaults = Subscription | ((contract: Contract<never>) => Subscription) | undefined

/** The defaults with the chosen channels beside them; a path this configuration does not declare is left out. */
function beside(own: Defaults, chosen: Readonly<Record<string, LogSpec>>): (contract: Contract<never>) => Subscription {
  return (contract) => {
    const kept = typeof own === 'function' ? own(contract) : own
    const base: Readonly<Record<string, unknown>> =
      kept === 'all'
        ? Object.fromEntries(resolve(contract, 'all').logs.map((l) => [l.path, l.spec]))
        : typeof kept === 'object'
          ? kept
          : {}
    const declared = Object.entries(chosen).filter(([path]) => Object.hasOwn(contract, path))
    return { ...base, ...Object.fromEntries(declared) } as Subscription
  }
}

function withChoices(method: Recording, table: ChannelTable<unknown>, choices: unknown): unknown {
  const chosen = channelLogs(table, choices as ChannelChoices<unknown> | undefined, method.name)
  const names = Object.keys(chosen)
  const held = method as Recording & { readonly [OWN]?: { readonly defaults: Defaults } }
  const own = held[OWN] === undefined ? (method.defaults as Defaults) : held[OWN].defaults
  const { [OWN]: _before, defaults: _current, ...rest } = held
  const defaults = names.length === 0 ? own : beside(own, chosen)
  return {
    ...rest,
    ...(defaults === undefined ? {} : { defaults }),
    ...(names.length === 0 ? {} : { [OWN]: { defaults: own } }),
    channels: { fit: channelInfo('fit', table), predict: {} },
    // A method, not a closure: a copy of this one with something else changed keeps the change.
    withObservables(this: Recording, next: { readonly fit?: unknown }): unknown {
      return withChoices(this, table, next.fit)
    },
    observed: (run: Run): unknown => observedOn(run, table, names, 'all'),
  }
}

/**
 * A method with typed channels: it records what it did before, and `withObservables` adds what is chosen.
 *
 * @param method - The method. Every channel names a path of its contract.
 * @param table - What a run can report.
 * @returns The method, with `channels`, `withObservables` and `observed`.
 * @example
 * ```ts
 * import { dict } from 'omai-engine/space'
 * import { defineMethod, observableMethod, scalar, session, stepChannel, valueTypes } from 'omai-engine/trace'
 * const count = defineMethod({
 *   name: 'count', config: dict({}),
 *   make: () => ({ name: 'count', config: {}, init: () => 0, step: (s: number, ctx) => { ctx.log('n', s); return s + 1 } }),
 *   contract: { n: scalar({ description: 'the count' }) },
 * })
 * const counting = observableMethod(count, { n: stepChannel('the count', valueTypes.integer()) })
 * const on = counting.withObservables({ fit: { n: true } })
 * const s = session(on, { mode: 'eager', steps: 3 })
 * Array.from(on.observed(s.run()).n.values.data) // => [0, 1, 2]
 * session(counting, { mode: 'eager', steps: 3 }).run().events.filter((e) => e.type === 'metric').length // => 0
 * ```
 */
export function observableMethod<M extends Recording, V>(method: M, table: ChannelTable<V>): ObservableMethod<M, V> {
  return withChoices(method, table as ChannelTable<unknown>, undefined) as ObservableMethod<M, V>
}
