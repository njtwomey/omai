// Block `block` of the bit stream of a key: the one place that fixes the counter layout of `randomBits`, so that code
// needing only a few words (the lazy blocks of `uniformStream`) reads the same words as the whole-array generator. The
// words are written into the caller's array, so no block allocates.
import { philoxInto } from './_philox.ts'

// The domain tag in the fourth counter word keeps bit generation and key derivation from ever sharing a block.
const BITS_TAG = 0

/**
 * Writes the first `count` (1 to 4) words of Philox block `block` (a non-negative integer) of the bit stream of the key
 * with these words to out[at], out[at + 1], ...
 */
export function bitsBlockInto(
  keyWords: readonly [number, number],
  block: number,
  out: Uint32Array,
  at: number,
  count: number,
): void {
  philoxInto(block >>> 0, Math.floor(block / 2 ** 32) >>> 0, 0, BITS_TAG, keyWords[0], keyWords[1], out, at, count)
}
