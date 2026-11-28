/**
 * The Philox4x32-10 block function (Salmon et al., 2011): a keyed bijection from a 128-bit counter to 128 random bits,
 * computed exactly in float64 arithmetic. It is the counter-based generator underneath every key in omai.
 */

import { philoxInto } from './_philox.ts'

/**
 * The Philox4x32-10 block function (Salmon et al., 2011): a keyed bijection from a 128-bit counter to 128 random bits.
 *
 * Counter-based generators need no mutable state: the same key and counter always give the same bits, and any block
 * can be computed directly. This makes every random draw in omai reproducible and order independent.
 *
 * @param counter - Four unsigned 32-bit words.
 * @param key - Two unsigned 32-bit words.
 * @returns Four unsigned 32-bit words.
 * @concept counter-based-rng
 * @see https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
 * @example
 * ```ts
 * import { philox4x32 } from 'omai-engine/random'
 * philox4x32([0, 0, 0, 0], [0, 0]) // => [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
 * ```
 */
export function philox4x32(
  counter: readonly [number, number, number, number],
  key: readonly [number, number],
): [number, number, number, number] {
  const out = new Uint32Array(4)
  philoxInto(counter[0], counter[1], counter[2], counter[3], key[0], key[1], out, 0, 4)
  return [out[0] as number, out[1] as number, out[2] as number, out[3] as number]
}
