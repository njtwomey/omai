/**
 * Compute a value the first time it is asked for and keep it: for a step of a computation that several results share
 * and that none of them may need.
 */

/**
 * A thunk that runs `make` on its first call and returns the same value from then on. A result of `undefined` or
 * `null` is not kept, so such a `make` runs again.
 *
 * @param make - The computation.
 * @returns The memoised thunk.
 * @example
 * ```ts
 * import { once } from 'omai-engine/base'
 * let calls = 0
 * const f = once(() => ++calls)
 * ;[f(), f(), calls] // => [1, 1, 1]
 * ```
 */
export function once<T>(make: () => T): () => T {
  let value: T | undefined
  return () => (value ??= make())
}
