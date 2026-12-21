/**
 * The small conventions every operator (and the engine) repeats, in one place: reading an argument of the context, the
 * flat message, a site divided by the power of its factor, the evidence that is not a number while a message has no
 * density yet, and the text of a caught error. Internal to message passing.
 */

import { ImproperMessageError, ParameterError } from './errors.ts'
import type { Arg, Eta, OperatorContext } from './types.ts'

/** The argument of port `i` of an operator context. */
export const arg = (c: OperatorContext, i: number): Arg => c.args[i] as Arg

/** Whether a message carries no information (every natural parameter is zero). */
export const isFlat = (eta: Eta | undefined): boolean => eta?.every((v) => v === 0) === true

/** A site message divided by the power of its factor (the site of the unpowered factor is returned as it is). */
export const perPower = (site: Eta, power: number): Eta => (power === 1 ? site : site.map((v) => v / power))

/** The evidence of an operator rule, `NaN` while a message has no density yet (the flat start of a run); any other error propagates. */
export function evidenceOrNaN(compute: () => number): number {
  try {
    return compute()
  } catch (err) {
    if (err instanceof ImproperMessageError) return Number.NaN
    throw err
  }
}

/**
 * A key for a cache: the text of a value in which every number is written in full (`NaN`, `Infinity` and `-Infinity` stay
 * distinct, which JSON does not do), arrays and objects recursively, so two values have one key exactly when they are the same numbers.
 * With `digits`, each finite number is written to that many significant digits instead, so numbers that agree to them share a key.
 */
export function keyOf(value: unknown, digits?: number): string {
  if (typeof value === 'number')
    return digits === undefined || !Number.isFinite(value) || value === 0 ? String(value) : value.toPrecision(digits)
  if (Array.isArray(value) || value instanceof Float64Array)
    return `[${Array.from(value as ArrayLike<unknown>, (v) => keyOf(v, digits)).join(',')}]`
  if (value !== null && typeof value === 'object')
    return `{${Object.entries(value)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
      .map(([k, v]) => `${JSON.stringify(k)}:${keyOf(v, digits)}`)
      .join(',')}}`
  return JSON.stringify(value) ?? 'undefined'
}

/**
 * The significant digits of the numbers in an operator's cache key ({@link memoKey}). The cavities that the ports of one factor
 * see in a sweep (and the cavities its evidence sees) are the same numbers to rounding: each is a belief divided by its own message,
 * so they differ in their last bits, and a key that wrote every bit missed for most of them and integrated again (the Student-t
 * factor with three random parameters computed 493 integrals where 360 were needed). Twelve digits match them (fourteen already
 * did) and are still far finer than any change a sweep makes; the marginals are the same to 1e-13 (`docs/probprog/ep.md` section 6).
 */
export const MEMO_KEY_DIGITS = 12

/** The key under which an operator keeps a computation in the engine's cache: its name and its inputs to {@link MEMO_KEY_DIGITS} digits. */
export const memoKey = (prefix: string, inputs: unknown): string => `${prefix}:${keyOf(inputs, MEMO_KEY_DIGITS)}`

/** What the cache holds for a computation that threw an `ImproperMessageError`: the error, thrown again by the next port that asks. */
class Failed {
  constructor(readonly error: ImproperMessageError) {}
}

/**
 * The value of `compute` kept in the context's cache under `key` (computed every time when the context has none). An
 * `ImproperMessageError` is kept too and thrown again for the same key, so a tilt that fails against some cavities fails once for
 * every port of the factor, not once per port (a chain of sixty states asks for sixty-one tilts of one set of cavities); any other
 * error is not kept.
 */
export function memoised<T>(c: OperatorContext, key: string, compute: () => T): T {
  const memo = c.memo
  if (memo === undefined) return compute()
  if (memo.has(key)) {
    const held = memo.get(key)
    if (held instanceof Failed) throw held.error
    return held as T
  }
  let value: T
  try {
    value = compute()
  } catch (err) {
    if (err instanceof ImproperMessageError) memo.set(key, new Failed(err))
    throw err
  }
  memo.set(key, value)
  return value
}

/** The text of a caught value: the message of an error, else the value as a string. */
export const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/** Refuse a damping outside [0, 1): the message is `who: damping must be in [0, 1), got ...` (code `value`). */
export function assertDamping(damping: number, who: string): void {
  if (!(damping >= 0 && damping < 1)) throw new ParameterError(`${who}: damping must be in [0, 1), got ${damping}`)
}
