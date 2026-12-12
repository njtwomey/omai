/**
 * Binary codes for embeddings: the sign of each coordinate packed 32 to a word, Hamming similarity as the number of
 * agreeing bits (an XOR and a population count per word), and the second pass of binary retrieval that rescores the
 * candidates the codes found with the full-precision scores (Shakir, Aarsen and Lee, 2024). A code is 32 times smaller than the
 * float32 vector it came from, and comparing two takes a few words of integer work.
 */

import { OmaiError } from '../../base/index.ts'
import {
  asTensor,
  concreteOrThrow,
  fromStorage,
  promoteFloat,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
  topk,
} from '../../tensor/index.ts'

/** Sign bits packed 32 to a word. */
export interface BinaryCodes {
  /** The packed words `[n, ceil(bits / 32)]`: coordinate `j` of a row is bit `j % 32` of word `floor(j / 32)`; the bits past `bits` are 0. */
  readonly words: Tensor<'int32'>
  /** The number of coordinates each code holds. */
  readonly bits: number
}

const isCodes = (x: unknown): x is BinaryCodes => typeof x === 'object' && x !== null && 'words' in x && 'bits' in x

/** The number of set bits of a 32-bit word. */
function popcount(word: number): number {
  const x = word >>> 0
  let v = x - ((x >>> 1) & 0x55555555)
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333)
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24
}

/**
 * The binary code of embeddings: bit `j` is 1 when coordinate `j` is positive (0 otherwise, so zero and negative give
 * 0), packed 32 to an int32 word.
 *
 * @param x - Embeddings `[n, d]` (or one vector `[d]`).
 * @returns The packed codes.
 * @throws OmaiError with code `shape` unless the input is a vector or a matrix.
 * @concept binary-quantisation
 * @index function Binary embedding codes: sign bits packed 32 to a word.
 * @example
 * ```ts
 * import { binaryCodes } from 'omai-engine/numerics/spatial'
 * import { toArray } from 'omai-engine/tensor'
 * // Bits 1, 0, 1, 1 from the right: 1 + 4 + 8.
 * toArray(binaryCodes([[1, -1, 0.5, 2]]).words) // => [[13]]
 * ```
 */
export function binaryCodes(x: TensorLike): BinaryCodes {
  const t = concreteOrThrow(promoteFloat(x)[0] as Tensor, 'binaryCodes')
  if (t.shape.length !== 1 && t.shape.length !== 2)
    throw new OmaiError('shape', `binaryCodes: expected [n, d] or [d], got [${t.shape.join(', ')}]`)
  const [n, d] = t.shape.length === 1 ? [1, t.shape[0] ?? 0] : [t.shape[0] ?? 0, t.shape[1] ?? 0]
  const width = Math.ceil(d / 32)
  // Bit packing has no tensor operation; this is an integer kernel over the storage, one pass.
  const words = new Int32Array(n * width)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < d; j++)
      if ((t.data[i * d + j] ?? 0) > 0)
        words[i * width + (j >> 5)] = (words[i * width + (j >> 5)] ?? 0) | (1 << (j & 31))
  return { words: fromStorage(words, [n, width], 'int32'), bits: d }
}

/**
 * The codes as ±1 coordinates `[n, bits]` (+1 for a set bit, -1 for a clear one), the form in which the agreement of two
 * codes is `(bits + <a, b>) / 2`.
 *
 * @param codes - Packed codes.
 * @returns The signs, float64.
 * @index function Binary codes unpacked to plus or minus one coordinates.
 * @example
 * ```ts
 * import { binaryCodes, unpackCodes } from 'omai-engine/numerics/spatial'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(unpackCodes(binaryCodes([[2, -1, 3]]))) // => [[1, -1, 1]]
 * ```
 */
export function unpackCodes(codes: BinaryCodes): Tensor {
  const n = codes.words.shape[0] ?? 0
  const width = codes.words.shape[1] ?? 0
  const out = new Float64Array(n * codes.bits)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < codes.bits; j++)
      out[i * codes.bits + j] = (((codes.words.data[i * width + (j >> 5)] ?? 0) >>> (j & 31)) & 1) === 1 ? 1 : -1
  return fromStorage(out, [n, codes.bits], 'float64')
}

/**
 * Hamming similarity: the number of bits on which each query code agrees with each stored code, the XOR of the words
 * counted by population count. Queries given as floats are binarised first (the symmetric binary search); give them as
 * the stored codes' own kind to compare two codes.
 *
 * @param queries - Query codes, or float embeddings `[q, d]` to binarise.
 * @param codes - The stored codes.
 * @returns The agreements `[q, n]` as float64, each between 0 and `bits`; `bits` minus it is the Hamming distance.
 * @throws OmaiError with code `shape` when the two sides have different bit counts.
 * @concept binary-quantisation
 * @index function Hamming similarity of binary codes: bits that agree, by XOR and popcount.
 * @example
 * ```ts
 * import { binaryCodes, hammingSimilarities } from 'omai-engine/numerics/spatial'
 * import { toArray } from 'omai-engine/tensor'
 * const stored = binaryCodes([[1, -1, -1], [-1, 1, -1]])
 * toArray(hammingSimilarities([[1, -1, 1]], stored)) // => [[2, 0]]
 * ```
 */
export function hammingSimilarities(queries: BinaryCodes | TensorLike, codes: BinaryCodes): Tensor {
  const q = isCodes(queries) ? queries : binaryCodes(queries)
  if (q.bits !== codes.bits)
    throw new OmaiError('shape', `hammingSimilarities: the queries have ${q.bits} bits and the codes ${codes.bits}`)
  const [nq, nc] = [q.words.shape[0] ?? 0, codes.words.shape[0] ?? 0]
  const width = codes.words.shape[1] ?? 0
  const out = new Float64Array(nq * nc)
  for (let a = 0; a < nq; a++)
    for (let b = 0; b < nc; b++) {
      let differing = 0
      for (let w = 0; w < width; w++)
        differing += popcount((q.words.data[a * width + w] ?? 0) ^ (codes.words.data[b * width + w] ?? 0))
      out[a * nc + b] = q.bits - differing
    }
  return fromStorage(out, [nq, nc], 'float64')
}

/**
 * The second pass of binary retrieval: the candidates a cheap stage found (by Hamming similarity), scored again by an
 * accurate one (the query's float vector against the candidates' float or int8 vectors), keeping the best `k`.
 *
 * @param candidates - The candidate document ids per query `[q, m]` (or `[m]`).
 * @param scores - The accurate score of each candidate, same shape, higher is better.
 * @param k - How many to keep (at most `m`).
 * @returns The best `k` ids and their scores, best first.
 * @throws OmaiError with code `shape` when the two inputs differ in shape.
 * @concept binary-quantisation
 * @index function Rescoring pass of binary-code retrieval.
 * @example
 * ```ts
 * import { rescore } from 'omai-engine/numerics/spatial'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(rescore([[7, 3, 5]], [[0.1, 0.9, 0.5]], 2).indices) // => [[3, 5]]
 * ```
 */
export function rescore(
  candidates: TensorLike,
  scores: TensorLike,
  k: number,
): { readonly indices: Tensor; readonly scores: Tensor } {
  const ids = asTensor(candidates)
  const s = asTensor(scores)
  if (ids.shape.join() !== s.shape.join())
    throw new OmaiError(
      'shape',
      `rescore: candidates [${ids.shape.join(', ')}] and scores [${s.shape.join(', ')}] differ`,
    )
  const best = topk(s, k)
  return { indices: takeAlongAxis(ids, best.indices, -1) as Tensor, scores: best.values as Tensor }
}
