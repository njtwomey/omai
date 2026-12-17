/**
 * What a search made of the candidates it evaluated. A candidate whose value is NaN does not compete: a search for the
 * best value passes over it, and a search for a goal ranks it after every number. The search carries on and counts both
 * kinds. The counts are in its state and in its result, the end reason says them when any were NaN, and a run that found
 * nothing and had no candidate with a number ends `diverged`.
 */

/**
 * The candidates a search has evaluated, by whether their value was a number.
 *
 * @index structure A search's counts of candidates with and without a number.
 */
export interface CandidateTally {
  /** Candidates whose value was a number, an infinite one included. */
  readonly succeeded: number
  /** Candidates whose value was NaN. */
  readonly nan: number
}

/**
 * The tally of a batch of candidate values, added to an earlier tally.
 *
 * @param values - The values of the candidates just evaluated.
 * @param before - The tally so far (default empty).
 * @returns The new tally.
 * @example
 * ```ts
 * import { tallyOf } from 'omai-engine/trace'
 * tallyOf([1, Number.NaN, -Infinity]) // => { succeeded: 2, nan: 1 }
 * tallyOf([2], { succeeded: 2, nan: 1 }) // => { succeeded: 3, nan: 1 }
 * ```
 */
export function tallyOf(values: ArrayLike<number>, before: CandidateTally = { succeeded: 0, nan: 0 }): CandidateTally {
  let nan = 0
  for (let i = 0; i < values.length; i++) if (Number.isNaN(values[i])) nan++
  return { succeeded: before.succeeded + values.length - nan, nan: before.nan + nan }
}

/**
 * Whether a search has met candidates with no value and none with one, the case in which it has nothing to answer with.
 *
 * @param tally - The search's counts.
 * @returns True when some candidates were NaN and none was a number.
 * @example
 * ```ts
 * import { noneScored } from 'omai-engine/trace'
 * noneScored({ succeeded: 0, nan: 3 }) // => true
 * noneScored({ succeeded: 0, nan: 0 }) // => false
 * ```
 */
export function noneScored(tally: CandidateTally): boolean {
  return tally.nan > 0 && tally.succeeded === 0
}
