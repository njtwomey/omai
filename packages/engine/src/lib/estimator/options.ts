/**
 * How an estimator is made, one way for all: a factory called with the hyperparameters to change
 * (`kMeans({ k: 3 })`), and `with` on what it returns for a copy with others changed. Both take the hyperparameters
 * through the same check, `estimatorOptions`, which every base applies in `with`: the options are an object of names
 * and values, and the estimator's own `update` (when it has one) applies them. `estimatorFactory` turns a prototype
 * estimator into its factory, whose call is its `with`.
 */

import { OmaiError } from '../base/index.ts'
import { levenshtein } from '../text/similarity.ts'

/**
 * What an option takes, as the factory's check reads it: `'boolean'`, `'number'` or `'string'`, a list of the words
 * it takes, or `'any'` for a value the check does not look into (a model, a function, an array, a union of kinds).
 * `null` and `undefined` pass every kind (they mean the default).
 */
export type OptionKind = 'boolean' | 'number' | 'string' | 'any' | readonly string[]

/** Every option of an estimator with what it takes: the keys are exactly the options of `H`. */
export type OptionSpec<H> = { readonly [K in keyof H]-?: OptionKind }

// The options of each estimator by its name, kept when its factory first runs; `with` reads them.
const registered = new Map<string, Readonly<Record<string, OptionKind>>>()

// Record an estimator's options under its name; two factories of one name keep the options of both.
function register(name: string, spec: Readonly<Record<string, OptionKind>>): void {
  const known = registered.get(name)
  if (known === undefined || known === spec) {
    registered.set(name, spec)
    return
  }
  const merged: Record<string, OptionKind> = { ...known }
  for (const [k, kind] of Object.entries(spec)) merged[k] = merged[k] === undefined || merged[k] === kind ? kind : 'any'
  registered.set(name, merged)
}

// Whether a value is what the kind takes.
function takes(kind: OptionKind, value: unknown): boolean {
  if (value === undefined || value === null || kind === 'any') return true
  if (typeof kind !== 'string') return typeof value === 'string' && kind.includes(value)
  return typeof value === kind
}

// The kind in words, for a message.
function kindText(kind: OptionKind): string {
  if (typeof kind !== 'string') return `one of ${kind.map((w) => `'${w}'`).join(', ')}`
  return kind === 'boolean' ? 'true or false' : `a ${kind}`
}

// The known name nearest to an unknown one, when it is close enough to be a slip.
function nearest(name: string, known: readonly string[]): string | undefined {
  let best: string | undefined
  let distance = Number.POSITIVE_INFINITY
  for (const k of known) {
    const d = levenshtein(name.toLowerCase(), k.toLowerCase())
    if (d < distance) {
      best = k
      distance = d
    }
  }
  return best !== undefined && distance <= Math.max(2, Math.floor(name.length / 4)) ? best : undefined
}

// Check the names and values given against the options, naming the option in the message.
function checkGiven(
  name: string,
  given: Readonly<Record<string, unknown>>,
  spec: Readonly<Record<string, OptionKind>>,
  alsoKnown: readonly string[],
  dotted: boolean,
): void {
  const known = [...new Set([...Object.keys(spec), ...alsoKnown])]
  for (const [option, value] of Object.entries(given)) {
    const kind = spec[option]
    if (kind === undefined) {
      if (alsoKnown.includes(option) || (dotted && option.includes('.'))) continue
      const near = nearest(option, known)
      throw new OmaiError(
        'value',
        `${name}: unknown option '${option}'${near === undefined ? '' : ` (did you mean '${near}'?)`}; its options are ` +
          known.join(', '),
      )
    }
    if (!takes(kind, value))
      throw new OmaiError('value', `${name}: option '${option}' takes ${kindText(kind)}, got ${JSON.stringify(value)}`)
  }
}

/**
 * The option table of an estimator derived from its defaults, so the table and the defaults cannot drift apart: an
 * option with a default takes the kind of that value (a number, a boolean or a string; an array or an object takes
 * `'any'`), and `kinds` says what a default cannot: the words of an option that takes one of a list, `'any'` for an
 * option that takes more than one kind, and the kind of each option that has no default.
 *
 * @param defaults - The estimator's defaults: exactly the options it reads that have a default.
 * @param kinds - The kinds the defaults cannot give.
 * @returns Every option with what it takes, for {@link checkOptions}.
 * @example
 * ```ts
 * import { optionTable } from 'omai-engine/estimator'
 * const table = optionTable<{ k: number; weights: string; scale?: boolean }>(
 *   { k: 5, weights: 'uniform' },
 *   { weights: ['uniform', 'distance'], scale: 'boolean' },
 * )
 * table // => { k: 'number', weights: ['uniform', 'distance'], scale: 'boolean' }
 * ```
 */
export function optionTable<H extends object>(defaults: Partial<H>, kinds: Partial<OptionSpec<H>>): OptionSpec<H> {
  const table: Record<string, OptionKind> = {}
  for (const [option, value] of Object.entries(defaults)) {
    const kind = typeof value
    table[option] = kind === 'number' || kind === 'boolean' || kind === 'string' ? kind : 'any'
  }
  for (const [option, kind] of Object.entries(kinds)) if (kind !== undefined) table[option] = kind as OptionKind
  return table as OptionSpec<H>
}

/**
 * Check the options given to an estimator's factory: every name must be one of its options and every value of the kind
 * the option takes, else it throws with a message that names the option (and the nearest name, for a slip). The
 * options are kept under the estimator's name, so its `with` checks the same way.
 *
 * @param name - The estimator's name (its `name`), for the message and the record.
 * @param given - The options given to the factory.
 * @param spec - Every option with what it takes.
 * @throws OmaiError `value` for an unknown option or a value of the wrong kind.
 * @index function Check a factory's options: unknown names and wrong kinds throw.
 * @example
 * ```ts
 * import { checkOptions } from 'omai-engine/estimator'
 * const spec = { k: 'number', weights: ['uniform', 'distance'], scale: 'boolean' } as const
 * checkOptions('demo', { k: 3 }, spec) // => undefined
 * checkOptions('demo', { kk: 3 }, spec) // => throws value
 * checkOptions('demo', { weights: 'none' }, spec) // => throws value
 * checkOptions('demo', { scale: 'no' }, spec) // => throws value
 * ```
 */
export function checkOptions<H extends object>(name: string, given: H | undefined, spec: OptionSpec<H>): void {
  const table = spec as Readonly<Record<string, OptionKind>>
  register(name, table)
  if (given === undefined) return
  if (given === null || typeof given !== 'object' || Array.isArray(given))
    throw new OmaiError('value', `${name}: the hyperparameters are given as an object of names and values`)
  checkGiven(name, given as Readonly<Record<string, unknown>>, table, [], false)
}

/**
 * Check that every name given is one of the names known, else throw with a message that names it (and the nearest known
 * name, for a slip). It is the name check of {@link checkOptions} for options whose values a space checks (the
 * configuration of a method), and keeps nothing.
 *
 * @param name - What takes the options, for the message.
 * @param given - The options given.
 * @param known - The names it takes.
 * @throws OmaiError `value` for an unknown name.
 * @example
 * ```ts
 * import { checkOptionNames } from 'omai-engine/estimator'
 * checkOptionNames('nuts', { numDraws: 10 }, ['numDraws', 'numWarmup']) // => undefined
 * checkOptionNames('nuts', { numDraw: 10 }, ['numDraws', 'numWarmup']) // => throws value
 * ```
 */
export function checkOptionNames(
  name: string,
  given: Readonly<Record<string, unknown>>,
  known: readonly string[],
): void {
  checkGiven(name, given, {}, known, false)
}

/**
 * Hyperparameters checked and applied the one way every estimator takes them: `given` must be an object of names and
 * values (or nothing), applied by `update` when the estimator has one, else over `base`. When the estimator's factory
 * declared its options (`checkOptions`), a name that is not one of them (nor of `base`) and a value of the wrong kind
 * throw; a dotted `step.param` name is left to the composite that routes it.
 *
 * @param name - The estimator, for the message.
 * @param base - The hyperparameters to change (the defaults, or the estimator's own).
 * @param given - The hyperparameters asked for.
 * @param update - The estimator's own way to apply changes, when it has one.
 * @returns The hyperparameters.
 * @throws OmaiError `value` for hyperparameters that are not an object, or, once the factory declared its options, an
 *   unknown name or a value of the wrong kind.
 * @example
 * ```ts
 * import { checkOptions, estimatorOptions } from 'omai-engine/estimator'
 * estimatorOptions('demo', { k: 3, tol: 1e-4 }, { k: 5 }) // => { k: 5, tol: 1e-4 }
 * checkOptions('declared', undefined, { k: 'number' })
 * estimatorOptions('declared', { k: 3 }, { kk: 5 }) // => throws value
 * ```
 */
export function estimatorOptions<H extends object, C = Readonly<Record<string, unknown>>>(
  name: string,
  base: H,
  given?: unknown,
  update?: (hyper: H, changes: C) => H,
): H {
  if (given === undefined) return base
  if (given === null || typeof given !== 'object' || Array.isArray(given))
    throw new OmaiError('value', `${name}: the hyperparameters are given as an object of names and values`)
  const spec = registered.get(name)
  if (spec !== undefined) checkGiven(name, given as Readonly<Record<string, unknown>>, spec, Object.keys(base), true)
  return update?.(base, given as C) ?? ({ ...base, ...given } as H)
}

/**
 * The factory of an estimator: called with the hyperparameters to change, it gives the estimator with them. `with` and
 * `withObservables` on the factory itself are those of the estimator with its defaults, kept for code written when
 * some estimators were values (`kMeans.with({ k: 3 })`).
 */
export type EstimatorFactory<E extends { readonly hyper: object }> = ((hyper?: Partial<E['hyper']>) => E) & {
  /** @deprecated Call the factory: `kMeans({ k: 3 })`, not `kMeans.with({ k: 3 })`. */
  with(changes: Partial<E['hyper']>): E
} & ObservablesOfDefaults<E>

/** The `withObservables` of an estimator with its defaults, on its factory (deprecated: call the factory first). */
export type ObservablesOfDefaults<E> = E extends { readonly withObservables: infer W }
  ? {
      /** @deprecated Call the factory first: `kMeans().withObservables(choices)`. */
      readonly withObservables: W
    }
  : unknown

/**
 * The factory of an estimator built with its defaults: calling it applies the hyperparameters given through the
 * estimator's `with` (so through `estimatorOptions`, as every base does), and calling it with nothing gives the
 * estimator with its defaults.
 *
 * @param prototype - The estimator with its default hyperparameters.
 * @param spec - Every option with what it takes (see `checkOptions`); with it, unknown names and wrong kinds throw.
 * @returns The factory.
 * @example
 * ```ts
 * import { defineEstimator, estimatorFactory, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = estimatorFactory(
 *   defineEstimator(
 *     {
 *       name: 'constant',
 *       kind: 'regressor',
 *       channels: NOTHING_TO_OBSERVE,
 *       fit: (_d, h) => ({ value: h.value }),
 *       methods: (p) => ({ predict: (x) => full([(x as number[][]).length], p.value) }),
 *     },
 *     { value: 1 },
 *   ),
 * )
 * constant().hyper // => { value: 1 }
 * constant({ value: 2 }).hyper // => { value: 2 }
 * ```
 */
export function estimatorFactory<
  E extends { readonly name: string; readonly hyper: object; with(changes: never): unknown },
>(prototype: E, spec?: OptionSpec<E['hyper']>): EstimatorFactory<E> {
  if (spec !== undefined) register(prototype.name, spec as Readonly<Record<string, OptionKind>>)
  const make = (hyper?: Partial<E['hyper']>): E =>
    hyper === undefined ? prototype : ((prototype.with as (changes: object) => E)(hyper as object) as E)
  const observables = (prototype as { readonly withObservables?: (choices: object) => unknown }).withObservables
  return Object.assign(make, {
    with: (changes: Partial<E['hyper']>): E => make(changes),
    ...(observables === undefined ? {} : { withObservables: observables }),
  }) as EstimatorFactory<E>
}
