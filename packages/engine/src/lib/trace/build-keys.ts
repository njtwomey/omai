/**
 * The key a run hands to what is built inside it without a key of its own. A session builds its method (`Method.make`,
 * the contract) under its build key, and a run draws its first state (`Algorithm.init`) under its init key; a thing made
 * there without a key (an `nn` module whose constructor was given none) asks {@link nextBuildKey} and takes the next key
 * of that scope, `foldIn(foldIn(key, BUILT), n)` for the n-th, numbered from 0 in each scope. So the weights a fit starts
 * from are a function of its key alone, whatever was built before it in the process, and the default context's counter
 * serves only what is built at top level, outside any run.
 */

import { foldIn, type Key } from '../random/index.ts'

// The tag folded into a scope's key before the count, so a scope's keys never meet the keys its owner derives itself
// (`foldIn(key, 3)` for a stream, say).
const BUILT = 0x6275696c

interface Scope {
  readonly key: Key
  count: number
}

// The scopes open now, innermost last: runs and builds are synchronous, so a stack is the whole story.
const open: Scope[] = []

/**
 * Run `build` with `key` as the key of what it builds without one: inside, {@link nextBuildKey} gives
 * `foldIn(foldIn(key, BUILT), 0)`, then `1`, and so on. Scopes nest; the innermost answers.
 *
 * @param key - The key of the scope (a session's build key, a run's init key).
 * @param build - What to run.
 * @returns What `build` returns.
 * @example
 * ```ts
 * import { withBuildKey, nextBuildKey } from 'omai-engine/trace'
 * import { key } from 'omai-engine/random'
 * const first = withBuildKey(key(1), () => nextBuildKey()?.words[0])
 * first === withBuildKey(key(1), () => nextBuildKey()?.words[0]) // => true
 * nextBuildKey() // => undefined
 * ```
 */
export function withBuildKey<T>(key: Key, build: () => T): T {
  open.push({ key, count: 0 })
  try {
    return build()
  } finally {
    open.pop()
  }
}

/**
 * The next key of the innermost scope opened by {@link withBuildKey}, or `undefined` outside every scope (the caller then
 * resolves its key at the public edge).
 *
 * @returns The key, or `undefined`.
 * @example
 * ```ts
 * import { nextBuildKey } from 'omai-engine/trace'
 * nextBuildKey() // => undefined
 * ```
 */
export function nextBuildKey(): Key | undefined {
  const scope = open.at(-1)
  if (scope === undefined) return undefined
  const n = scope.count
  scope.count += 1
  return foldIn(foldIn(scope.key, BUILT), n)
}
