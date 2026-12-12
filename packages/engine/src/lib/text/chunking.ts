/**
 * Fixed-length chunking of a token sequence with overlap, the first step of a retrieval pipeline: a long document is cut
 * into windows that are embedded and ranked on their own. `chunkSpans` gives the half-open windows of a document of a
 * given length; `chunkTokens` gives the tokens in them.
 */
import { OmaiError } from '../base/index.ts'
import { add, arange, minimum, mul, stack, toArray } from '../tensor/index.ts'

/** Options of {@link chunkSpans} and {@link chunkTokens}. */
export interface ChunkOptions {
  /** Tokens per chunk (a positive integer). */
  readonly size: number
  /** Tokens shared by neighbouring chunks, 0 to size - 1 (default 0). */
  readonly overlap?: number
}

/**
 * The half-open token windows [start, end) of a document cut into chunks of `size` tokens that start every
 * `size - overlap` tokens. The last window is moved back to end at the document's end and keeps `size` tokens (so it may
 * overlap its neighbour by more than `overlap`); a document of `size` tokens or fewer is one window. Every span of at
 * most `overlap + 1` tokens lies inside one window, so an answer that short is never split across chunks.
 *
 * @param length - The number of tokens in the document (a non-negative integer).
 * @param options - The chunk size and the overlap.
 * @returns The windows in order, as [start, end) pairs (one empty window [0, 0] for an empty document).
 * @throws OmaiError with code `value` for a `size` that is not a positive integer, an `overlap` outside 0 to size - 1 or a negative `length`.
 * @concept retrieval
 * @index function Fixed-length chunk windows with overlap over a document of given length.
 * @example
 * ```ts
 * import { chunkSpans } from 'omai-engine/text'
 * // Windows of 4 tokens sharing 1: they start every 3 tokens, and the last one is pulled back to end at token 10.
 * chunkSpans(10, { size: 4, overlap: 1 }) // => [[0, 4], [3, 7], [6, 10]]
 * chunkSpans(3, { size: 4 }) // => [[0, 3]]
 * ```
 */
export function chunkSpans(length: number, options: ChunkOptions): [number, number][] {
  const { size } = options
  const overlap = options.overlap ?? 0
  if (!Number.isInteger(size) || size < 1)
    throw new OmaiError('value', `chunkSpans: size must be a positive integer, got ${size}`)
  if (!Number.isInteger(overlap) || overlap < 0 || overlap >= size)
    throw new OmaiError(
      'value',
      `chunkSpans: overlap must be an integer from 0 to size - 1 (${size - 1}), got ${overlap}`,
    )
  if (!Number.isInteger(length) || length < 0)
    throw new OmaiError('value', `chunkSpans: length must be a non-negative integer, got ${length}`)
  if (length <= size) return [[0, length]]
  const stride = size - overlap
  // Windows start every stride tokens until one reaches the end, and that one is pulled back to end there.
  const count = Math.ceil((length - size) / stride) + 1
  const starts = minimum(mul(arange(count), stride), length - size)
  return toArray(stack([starts, add(starts, size)], 1)) as [number, number][]
}

/**
 * The tokens of each chunk of {@link chunkSpans}: windows of `size` tokens starting every `size - overlap` tokens, the
 * last one ending at the end of the document.
 *
 * @param tokens - The document's tokens (words, ids, characters).
 * @param options - The chunk size and the overlap.
 * @returns One array of tokens per chunk, in order.
 * @throws OmaiError with code `value` as {@link chunkSpans}.
 * @concept retrieval
 * @index function Tokens of each text chunk.
 * @example
 * ```ts
 * import { chunkTokens } from 'omai-engine/text'
 * chunkTokens(['a', 'b', 'c', 'd', 'e'], { size: 3, overlap: 1 }) // => [['a', 'b', 'c'], ['c', 'd', 'e']]
 * ```
 */
export function chunkTokens<T>(tokens: readonly T[], options: ChunkOptions): T[][] {
  return chunkSpans(tokens.length, options).map(([start, end]) => tokens.slice(start, end))
}
