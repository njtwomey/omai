/**
 * Immutable random keys in the style of JAX PRNG keys: two 32-bit words, created from a seed and derived with `split`
 * (several independent keys) and `foldIn` (a key per step or episode). Random bits come from the Philox counter-based
 * generator, and `keyFromPath` derives a key from a seed and a path of names.
 *
 * @index structure Immutable counter-based keys: key, split and foldIn.
 */

import { OmaiError } from '../base/index.ts'
import { bitsBlockInto } from './_bits.ts'
import { philox4x32 } from './philox.ts'

/**
 * An immutable random key (two 32-bit words), in the style of JAX PRNG keys.
 *
 * Functions that need randomness take a key argument and never advance hidden state. To make several independent draws,
 * {@link split} the key; reusing a key reproduces the same draw.
 *
 * @concept counter-based-rng
 */
export interface Key {
  readonly kind: 'key'
  readonly words: readonly [number, number]
}

// Domain tags in the fourth counter word keep key derivation and bit generation (`_bits.ts`) from ever sharing a block.
const SPLIT_TAG = 0x53504c54
const FOLD_TAG = 0x464f4c44

/**
 * Create a key from an integer seed.
 *
 * @param seed - A non-negative safe integer.
 * @returns The key.
 * @throws OmaiError with code `value` for negative or non-integer seeds.
 * @concept counter-based-rng
 * @index function Create a random key from an integer seed.
 * @example
 * ```ts
 * import { key } from 'omai-engine/random'
 * key(42).words // => [42, 0]
 * ```
 */
export function key(seed: number): Key {
  if (!Number.isSafeInteger(seed) || seed < 0) {
    throw new OmaiError('value', `key: seed must be a non-negative safe integer, got ${seed}`, { seed })
  }
  return { kind: 'key', words: [seed >>> 0, Math.floor(seed / 2 ** 32) >>> 0] }
}

/**
 * Derive `n` independent keys from one key.
 *
 * @param k - The parent key; do not use it again for draws after splitting.
 * @param n - Number of child keys (default 2).
 * @returns The child keys.
 * @index function Derive n independent keys from one key.
 * @example
 * ```ts
 * import { key, split } from 'omai-engine/random'
 * const [a, b] = split(key(0))
 * a?.words[0] === b?.words[0] // => false
 * ```
 */
export function split(k: Key, n = 2): Key[] {
  const out: Key[] = []
  for (let i = 0; i < n; i++) {
    const [w0, w1] = philox4x32([i, 0, 0, SPLIT_TAG], k.words)
    out.push({ kind: 'key', words: [w0, w1] })
  }
  return out
}

/**
 * Derive a key from a parent key and an integer, such as a step or episode number.
 *
 * @param k - The parent key.
 * @param data - An unsigned 32-bit integer.
 * @returns The derived key; the same inputs always give the same key.
 * @throws OmaiError with code `value` unless `data` is an integer in `[0, 2^32)` (a wrapped or truncated part would
 *   share its key with another).
 * @index function Derive a key from a parent key and an integer (a step).
 * @example
 * ```ts
 * import { key, foldIn } from 'omai-engine/random'
 * foldIn(key(0), 3).words[0] === foldIn(key(0), 3).words[0] // => true
 * ```
 */
export function foldIn(k: Key, data: number): Key {
  if (!Number.isInteger(data) || data < 0 || data > 0xffffffff) {
    throw new OmaiError('value', `foldIn: data must be an integer in [0, 2^32), got ${data}`)
  }
  const [w0, w1] = philox4x32([data >>> 0, 0, 0, FOLD_TAG], k.words)
  return { kind: 'key', words: [w0, w1] }
}

/**
 * `n` random unsigned 32-bit words from a key.
 *
 * @param k - The key.
 * @param n - Number of words.
 * @returns The words.
 * @example
 * ```ts
 * import { key, randomBits } from 'omai-engine/random'
 * randomBits(key(0), 4).length // => 4
 * ```
 */
export function randomBits(k: Key, n: number): Uint32Array {
  const out = new Uint32Array(n)
  for (let block = 0; block * 4 < n; block++) bitsBlockInto(k.words, block, out, block * 4, Math.min(4, n - block * 4))
  return out
}

/**
 * Test whether a value is a {@link Key}.
 *
 * @param value - Any value.
 * @returns `true` for keys.
 * @example
 * ```ts
 * import { isKey, key } from 'omai-engine/random'
 * isKey(key(1)) // => true
 * ```
 */
export function isKey(value: unknown): value is Key {
  return typeof value === 'object' && value !== null && (value as { kind?: unknown }).kind === 'key'
}

// FNV-1a: a stable 32-bit hash of a name, so key paths are reproducible across platforms.
function hashName(name: string): number {
  let h = 0x811c9dc5
  for (let i = 0; i < name.length; i++) {
    h ^= name.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h >>> 0
}

/**
 * Derive a key from a seed and a path of names and numbers. The same path always gives the same key, whatever else
 * has been drawn, which is how contexts give every part of a program its own reproducible randomness.
 *
 * A name is hashed to 32 bits (FNV-1a) and folded in like a number, so a name and the number equal to its hash give
 * the same key, and two names can collide in principle (one pair in about 2^32); paths in practice are short and
 * chosen, so this does not arise, but a path must not mix names with numbers that could equal their hashes.
 *
 * @param seed - The root seed.
 * @param path - Names (hashed) and non-negative integers below 2^32 (folded in directly).
 * @returns The derived key.
 * @throws OmaiError with code `value` for a numeric part that is not an integer in `[0, 2^32)`.
 * @concept counter-based-rng
 * @example
 * ```ts
 * import { keyFromPath } from 'omai-engine/random'
 * keyFromPath(0, 'init', 3).words[0] === keyFromPath(0, 'init', 3).words[0] // => true
 * keyFromPath(0, 'init').words[0] === keyFromPath(0, 'data').words[0] // => false
 * ```
 */
export function keyFromPath(seed: number, ...path: readonly (string | number)[]): Key {
  let k = key(seed)
  for (const part of path) k = foldIn(k, typeof part === 'number' ? part : hashName(part))
  return k
}
