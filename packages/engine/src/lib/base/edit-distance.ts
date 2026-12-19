/**
 * Edit distance on short sequences, at the foundation so that every domain can use it: the Levenshtein distance (moved
 * here from `text`, which re-exports it with the rest of its similarity measures) and the "did you mean" of an unknown
 * option name, which the option checks of estimators and the configuration check of every method share.
 */

import { OmaiError } from './errors.ts'

/** A sequence to compare: a string (compared by code point) or an array of tokens. */
export type Sequence<T> = string | readonly T[]

/** The costs of the edit operations (default 1 each). */
export interface EditWeights {
  readonly insertion?: number
  readonly deletion?: number
  readonly substitution?: number
}

/**
 * The elements of a sequence: code points of a string, or the array itself.
 *
 * @param s - The sequence.
 * @returns Its elements.
 * @example
 * ```ts
 * import { sequenceElements } from 'omai-engine/base'
 * sequenceElements('ab') // => ['a', 'b']
 * ```
 */
export function sequenceElements<T>(s: Sequence<T>): readonly (T | string)[] {
  return typeof s === 'string' ? Array.from(s) : s
}

/**
 * The Levenshtein (edit) distance: the least total cost of insertions, deletions and substitutions turning `a` into
 * `b` (unit costs by default, as rapidfuzz's Levenshtein.distance).
 *
 * @param a - The source.
 * @param b - The target.
 * @param weights - Operation costs (default 1 each).
 * @returns The distance.
 * @concept edit-distance
 * @index function The Levenshtein distance.
 * @example
 * ```ts
 * import { levenshtein } from 'omai-engine/base'
 * levenshtein('kitten', 'sitting') // => 3
 * levenshtein('kitten', 'sitting', { substitution: 2 }) // => 5
 * ```
 */
export function levenshtein<T>(a: Sequence<T>, b: Sequence<T>, weights: EditWeights = {}): number {
  const x = sequenceElements(a)
  const y = sequenceElements(b)
  const ins = weights.insertion ?? 1
  const del = weights.deletion ?? 1
  const sub = weights.substitution ?? 1
  // No insertions cost nothing, also when one costs Infinity (0 * Infinity is not a number).
  let prev = Float64Array.from({ length: y.length + 1 }, (_, j) => (j === 0 ? 0 : j * ins))
  let cur = new Float64Array(y.length + 1)
  for (let i = 1; i <= x.length; i++) {
    cur[0] = i * del
    for (let j = 1; j <= y.length; j++) {
      const same = x[i - 1] === y[j - 1]
      cur[j] = Math.min((prev[j] ?? 0) + del, (cur[j - 1] ?? 0) + ins, (prev[j - 1] ?? 0) + (same ? 0 : sub))
    }
    ;[prev, cur] = [cur, prev]
  }
  return prev[y.length] ?? 0
}

/**
 * The known name nearest to an unknown one, when it is close enough to be a slip (an edit distance, ignoring case, of
 * at most two or a quarter of the name).
 *
 * @param name - The name given.
 * @param known - The names known.
 * @returns The nearest known name, or `undefined` when none is close.
 * @example
 * ```ts
 * import { nearestName } from 'omai-engine/base'
 * nearestName('numDraw', ['numDraws', 'numWarmup']) // => 'numDraws'
 * nearestName('colour', ['numDraws', 'numWarmup']) // => undefined
 * ```
 */
export function nearestName(name: string, known: readonly string[]): string | undefined {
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

/**
 * The error for an option name that is not one of the names known: it names the option, the nearest known name when
 * the option looks like a slip of it, and every known name.
 *
 * @param who - What takes the options, for the message.
 * @param option - The unknown name.
 * @param known - The names known.
 * @returns The error (code `value`), to throw.
 * @example
 * ```ts
 * import { unknownOption } from 'omai-engine/base'
 * unknownOption('nuts', 'numDraw', ['numDraws']).message // => "nuts: unknown option 'numDraw' (did you mean 'numDraws'?); its options are numDraws"
 * ```
 */
export function unknownOption(who: string, option: string, known: readonly string[]): OmaiError {
  const near = nearestName(option, known)
  return new OmaiError(
    'value',
    `${who}: unknown option '${option}'${near === undefined ? '' : ` (did you mean '${near}'?)`}; its options are ` +
      known.join(', '),
  )
}
