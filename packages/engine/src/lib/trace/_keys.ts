/**
 * The keys of a run, written once. A run has one root key: the key it was given, else `key(seed)` (seed 0 when none
 * is given), by {@link rootKey}. Under the root, `init` seeds `Algorithm.init`, `steps` is the key every step key is
 * folded from (step `t` draws from `foldIn(foldIn(root, steps), t)`), and `make` seeds what a session's
 * `Method.make` builds. They are what lets `resume`, `seek` and `fork` reproduce a run exactly, so the drivers and
 * the session read them from here and nowhere else. A run id names the seed of a root that is `key(n)`, and the key's
 * words otherwise ({@link rootLabel}). Internal.
 */

import { type Key, key as makeKey } from '../random/index.ts'

/** The tags folded into a run's root key. */
export const keyTags = { init: 0, steps: 1, make: 7 } as const

/**
 * The root key of a run: the key given, else `key(seed)`, `key(0)` when neither is given. A run is the public edge
 * of the trace layer, and this is its one rule for a missing key (a call above it resolves with `resolveKey`).
 */
export function rootKey(options: { readonly key?: Key | undefined; readonly seed?: number | undefined }): Key {
  return options.key ?? makeKey(options.seed ?? 0)
}

/** The seed `n` of a root that is `key(n)`; `undefined` for any other key (a derived one). */
export function seedOf(root: Key): number | undefined {
  return root.words[1] === 0 ? root.words[0] : undefined
}

/** What a run id says of its root: the seed of a root that is `key(n)`, else `k` and the key's two words in hex. */
export function rootLabel(root: Key): string {
  const seed = seedOf(root)
  if (seed !== undefined) return String(seed)
  const hex = (w: number): string => (w >>> 0).toString(16).padStart(8, '0')
  return `k${hex(root.words[0])}${hex(root.words[1])}`
}
