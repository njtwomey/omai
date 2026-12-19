/**
 * Typed probes: what a method computes from a state when it is asked, declared once as a table. Each probe says what it
 * is, what it costs, the arguments it takes (a space each, with its default and range) and, through its `compute`, the
 * type of what it gives back. From a table come the contract's derived paths (`probeSources`: they fill in the defaults
 * and refuse an argument the probe does not take or a value outside its range), the listing a model shows
 * (`probeInfo`), and the typed `probe` of a session (`TypedProbes`): `session.probe(t, 'model/decision-surface',
 * { resolution: 50 })` is checked as it is written and returns the probe's own type. A probe table is to derived paths
 * what a channel table is to logged ones.
 *
 * @index structure Typed probes: declare once, list, and ask a session for them.
 */

import { type Json, OmaiError, unknownOption } from '../base/index.ts'
import { contains, defaults, type Space, type SpaceValue, type SpaceValueOf } from '../space/index.ts'
import { rangeText } from './_range.ts'
import { type Derived, type DerivedSource, derived } from './contract.ts'

/** The arguments of a probe: a space for each name, with its default (`int(2, 400, { default: 30 })`). */
export type ProbeArgSpaces = Readonly<Record<string, Space>>

/** The values of the arguments that a set of spaces declares: `{ resolution: number }` for `{ resolution: int(...) }`. */
export type ProbeArgValues<A extends ProbeArgSpaces> = { readonly [N in keyof A]: SpaceValueOf<A[N]> }

/** The arguments of a probe that takes none. */
export type NoArgs = Record<never, never>

/**
 * One probe. `S` is the state it reads, `A` the values of its arguments, `R` what it returns and `X` what it is given
 * beside the state (the data and the fitted model, for an estimator's probe). What it returns may be written to a tape
 * when a run subscribes to its path, so it is JSON or an exposition record.
 */
export interface ProbeDecl<S, A, R, X = undefined> {
  readonly description: string
  /** `dear` when it does real work (predicts every training row, fills a grid): a run that logs every path logs it rarely. */
  readonly cost: 'cheap' | 'dear'
  /** A space for each argument: its default, its range and what it means. */
  readonly args: { readonly [N in keyof A]: Space }
  /** The value at a state, with every argument given (a caller's, or its default). */
  compute(state: S, args: A, context: X): R
}

/** Any probe over states `S` given `X`, whatever its arguments and result: what a table holds. */
export interface AnyProbe<S = never, X = never> {
  readonly description: string
  readonly cost: 'cheap' | 'dear'
  readonly args: ProbeArgSpaces
  compute(state: S, args: never, context: X): unknown
}

/** The probes of a method over states `S`, each given `X` beside the state: what {@link probeSources} takes. */
export type ProbeTable<S = never, X = never> = Readonly<Record<string, AnyProbe<S, X>>>

/** What a probe of a table is asked with: any of its arguments, the rest at their defaults; nothing for one that takes none. */
export type ProbeArgsIn<D> = D extends { compute(state: never, args: infer A, context: never): unknown }
  ? [keyof A] extends [never]
    ? Readonly<Record<string, never>>
    : Partial<A>
  : never

/** What a probe of a table returns. */
export type ProbeResult<D> = D extends { compute(state: never, args: never, context: never): infer R } ? R : never

/** The table without the paths of another (what a session's own `probe` keeps for its untyped derived paths). */
type Unlisted<N, T> = N extends keyof T ? never : unknown

/**
 * The `probe` of a session whose probes are declared in a table `T`: a path of the table takes that probe's arguments
 * (each optional, a misspelt one a compile error) and returns its type; any other derived path of the contract (`K`),
 * one declared with `derived` alone, takes JSON and returns `Derived` as before.
 */
export interface TypedProbes<T, K extends string = string> {
  /**
   * A probe of the table, computed on the state at step `t`.
   *
   * @param t - A reached step.
   * @param path - The probe.
   * @param args - Its arguments; each one left out takes its default.
   * @returns What the probe returns.
   */
  probe<N extends keyof T & string>(t: number, path: N, args?: ProbeArgsIn<T[N]>): ProbeResult<T[N]>
  /**
   * Any other derived path of the contract, computed on the state at step `t`.
   *
   * @param t - A reached step.
   * @param path - The path.
   * @param args - Its arguments, as JSON.
   * @returns The value.
   */
  probe<N extends K>(t: number, path: N & Unlisted<N, T>, args?: Json): Derived
}

/** One probe as a model lists it: what it is, what it costs, and its arguments. */
export interface ProbeInfo<N extends string = string> {
  readonly name: N
  readonly description: string
  readonly cost: 'cheap' | 'dear'
  /** A space for each argument, with its default and range. */
  readonly args: ProbeArgSpaces
}

/** The probes of a table listed by name. */
export type ProbeIndex<T> = { readonly [N in keyof T & string]: ProbeInfo<N> }

/** The options of {@link probe}: `args` and `cost` may be left out (none, and `cheap`). */
export interface ProbeOptions<S, A extends ProbeArgSpaces, R, X> {
  readonly description: string
  readonly cost?: 'cheap' | 'dear'
  readonly args?: A
  compute(state: S, args: ProbeArgValues<A>, context: X): R
}

/**
 * Declare a probe: its description, cost and arguments, and what it computes. The types of the arguments follow from
 * their spaces and the type of the result from `compute`, so a table of these needs no type written by hand.
 *
 * @param options - The description, the cost (default `cheap`), the arguments (default none) and `compute`.
 * @returns The probe.
 * @index function Declare a probe: arguments with defaults and ranges, a typed result.
 * @example
 * ```ts
 * import { int } from 'omai-engine/space'
 * import { probe } from 'omai-engine/trace'
 * const top = probe({
 *   description: 'the largest values of the state',
 *   args: { k: int(1, 10, { default: 2, description: 'how many' }) },
 *   compute: (state: readonly number[], { k }) => [...state].sort((a, b) => b - a).slice(0, k),
 * })
 * top.compute([3, 1, 4, 1, 5], { k: 2 }, undefined) // => [5, 4]
 * top.cost // => 'cheap'
 * ```
 */
export function probe<S, R, X = undefined, A extends ProbeArgSpaces = NoArgs>(
  options: ProbeOptions<S, A, R, X>,
): ProbeDecl<S, ProbeArgValues<A>, R, X> {
  return {
    description: options.description,
    cost: options.cost ?? 'cheap',
    args: (options.args ?? {}) as { readonly [N in keyof ProbeArgValues<A>]: Space },
    compute: options.compute,
  }
}

/**
 * The arguments of a call of a probe, checked and complete: every name given must be one of the probe's (a slip gets
 * the nearest name), every value must lie in its space, and each one not given takes its default.
 *
 * @param args - The probe's argument spaces.
 * @param given - What the caller gave (nothing, or a record).
 * @param who - The probe, for messages.
 * @returns The values of every argument.
 * @throws OmaiError with code `value` for arguments that are not a record, a name the probe does not take, or a value
 *   outside its space.
 * @example
 * ```ts
 * import { int } from 'omai-engine/space'
 * import { probeArgs } from 'omai-engine/trace'
 * const args = { resolution: int(2, 400, { default: 30 }) }
 * probeArgs(args, undefined, 'surface') // => { resolution: 30 }
 * probeArgs(args, { resolution: 50 }, 'surface') // => { resolution: 50 }
 * ```
 */
export function probeArgs(
  args: ProbeArgSpaces,
  given: Json | undefined,
  who: string,
): Readonly<Record<string, SpaceValue>> {
  if (given !== undefined && given !== null && (typeof given !== 'object' || Array.isArray(given)))
    throw new OmaiError('value', `${who}: the arguments are a record of names and values, got ${JSON.stringify(given)}`)
  const record = (given ?? {}) as Readonly<Record<string, Json>>
  const known = Object.keys(args)
  for (const name of Object.keys(record)) if (!known.includes(name)) throw unknownOption(who, name, known)
  const out: Record<string, SpaceValue> = {}
  for (const [name, space] of Object.entries(args)) {
    const value = record[name]
    if (value === undefined) {
      out[name] = defaults(space)
      continue
    }
    if (!contains(space, value as SpaceValue))
      throw new OmaiError(
        'value',
        `${who}: ${name} = ${JSON.stringify(value)} is outside its range (${rangeText(space)})`,
      )
    out[name] = value as SpaceValue
  }
  return out
}

/**
 * The contract paths of a probe table, to spread into a method's contract: one derived path per probe, which checks
 * and completes its arguments ({@link probeArgs}) and computes the probe with the context given.
 *
 * @param table - The probes.
 * @param context - What every probe is given beside the state.
 * @param who - The method, for messages.
 * @returns A derived source per probe, under its name, with its arguments' spaces.
 * @example
 * ```ts
 * import { int } from 'omai-engine/space'
 * import { probe, probeSources } from 'omai-engine/trace'
 * const table = {
 *   'model/scaled': probe({
 *     description: 'the state times a factor',
 *     args: { by: int(1, 10, { default: 2 }) },
 *     compute: (s: number, { by }) => s * by,
 *   }),
 * }
 * const sources = probeSources(table, undefined, 'demo')
 * sources['model/scaled'].compute(3) // => 6
 * sources['model/scaled'].compute(3, { by: 5 }) // => 15
 * ```
 */
export function probeSources<S, X, T extends ProbeTable<S, X>>(
  table: T,
  context: X,
  who: string,
): { readonly [N in keyof T]: DerivedSource<S> } {
  const out: Record<string, DerivedSource<S>> = {}
  for (const [path, decl] of Object.entries(table)) {
    out[path] = derived<S>({
      description: decl.description,
      cost: decl.cost,
      args: decl.args,
      compute: (state, given) =>
        decl.compute(state, probeArgs(decl.args, given, `${who}: probe '${path}'`) as never, context) as Derived,
    })
  }
  return out as { readonly [N in keyof T]: DerivedSource<S> }
}

/**
 * The probes of a table listed by name: description, cost and the space of each argument, plain data.
 *
 * @param table - The probes.
 * @returns One entry per probe, in the order of the table.
 * @example
 * ```ts
 * import { int } from 'omai-engine/space'
 * import { probe, probeInfo } from 'omai-engine/trace'
 * const table = { 'model/top': probe({ description: 'the top k', args: { k: int(1, 9) }, compute: (s: number) => s }) }
 * Object.keys(probeInfo(table)['model/top'].args) // => ['k']
 * ```
 */
export function probeInfo<T extends object>(table: T): ProbeIndex<T> {
  return Object.fromEntries(
    Object.entries(table as ProbeTable).map(([name, decl]) => [
      name,
      { name, description: decl.description, cost: decl.cost, args: decl.args as ProbeArgSpaces },
    ]),
  ) as ProbeIndex<T>
}
