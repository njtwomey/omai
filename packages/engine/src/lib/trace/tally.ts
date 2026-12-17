/**
 * What a search made of the candidates it evaluated. A search passes over a candidate whose value is NaN, carries on,
 * and counts both kinds. The counts are in its state and in its result, the end reason says them when any were passed
 * over, and a run in which no candidate gave a number ends `diverged`.
 */

/**
 * The candidates a search has evaluated, by whether their value was a number.
 *
 * @index structure A search's counts of candidates with and without a number.
 */
export interface CandidateTally {
  /** Candidates whose value was a number, an infinite one included. */
  readonly succeeded: number
  /** Candidates whose value was NaN, which the search passed over. */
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
