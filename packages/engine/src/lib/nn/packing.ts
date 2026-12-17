/**
 * Packing documents into fixed-length training sequences: concatenate and cut, best-fit decreasing, or one piece per
 * sequence with padding, with the cost of each (padding, and tokens cut off from the start of their document) and the
 * attention mask of a packed sequence.
 */

import { OmaiError } from '../base/index.ts'
import { tensor } from '../tensor/index.ts'
import { attentionMask } from './functional/attention-masks.ts'

/** One position of a packed sequence: the document it comes from and the token's index in it, or padding. */
export interface PackedCell {
  /** The document's index in `lengths`, or -1 for padding. */
  readonly doc: number
  /** The token's position in its document (0 for its first token); -1 for padding. */
  readonly pos: number
}

/** How documents are put into sequences. */
export type PackingMethod = 'concatenate' | 'best-fit' | 'pad'

const PADDING: PackedCell = { doc: -1, pos: -1 }

const span = (doc: number, start: number, end: number): PackedCell[] => {
  const cells: PackedCell[] = []
  for (let pos = start; pos < end; pos++) cells.push({ doc, pos })
  return cells
}

const padded = (row: readonly PackedCell[], seqLen: number): PackedCell[] => {
  const out = [...row]
  while (out.length < seqLen) out.push(PADDING)
  return out
}

/**
 * Pack documents of the given token lengths (each including its end-of-document token) into sequences of `seqLen` tokens:
 *
 * - `concatenate`: join the documents in order and cut the stream every `seqLen` tokens; only the last sequence is padded,
 *   and documents are cut where a sequence ends.
 * - `best-fit`: cut documents longer than a sequence into pieces of at most `seqLen`, then place the pieces longest
 *   first, each in the open sequence with the least room that still holds it (best-fit decreasing; Ding et al. 2024),
 *   starting a new sequence when none does. Little padding, and a document is cut only if it is longer than a sequence.
 * - `pad`: each piece of each document in a sequence of its own, padded.
 *
 * @param lengths - The token count of each document.
 * @param seqLen - The sequence length (a positive integer).
 * @param method - The packing.
 * @returns The sequences, each `seqLen` cells.
 * @throws OmaiError (`value`) for a sequence length that is not a positive integer or a document length that is not a
 *   non-negative integer.
 * @reference Ding et al. (2024), Fewer truncations improve language modeling.
 * @index function Pack documents into fixed-length sequences: concatenate, best-fit or pad.
 * @example
 * ```ts
 * import { packSequences } from 'omai-engine/nn'
 * const docs = (m: 'concatenate' | 'best-fit') => packSequences([4, 3, 2, 5], 6, m).map((row) => row.map((c) => c.doc))
 * docs('concatenate') // => [[0, 0, 0, 0, 1, 1], [1, 2, 2, 3, 3, 3], [3, 3, -1, -1, -1, -1]]
 * docs('best-fit') // => [[3, 3, 3, 3, 3, -1], [0, 0, 0, 0, 2, 2], [1, 1, 1, -1, -1, -1]]
 * ```
 */
export function packSequences(lengths: readonly number[], seqLen: number, method: PackingMethod): PackedCell[][] {
  if (!Number.isInteger(seqLen) || seqLen < 1)
    throw new OmaiError('value', `packSequences: the sequence length must be a positive integer, got ${seqLen}`)
  for (const n of lengths)
    if (!Number.isInteger(n) || n < 0)
      throw new OmaiError('value', `packSequences: document lengths must be non-negative integers, got ${n}`)
  if (method === 'concatenate') {
    const stream = lengths.flatMap((n, doc) => span(doc, 0, n))
    const rows: PackedCell[][] = []
    for (let start = 0; start < stream.length; start += seqLen)
      rows.push(padded(stream.slice(start, start + seqLen), seqLen))
    return rows
  }
  // Every document in pieces of at most seqLen tokens, in order: [doc, start, end).
  const pieces: [number, number, number][] = []
  lengths.forEach((n, doc) => {
    for (let start = 0; start < n; start += seqLen) pieces.push([doc, start, Math.min(n, start + seqLen)])
  })
  if (method === 'pad') return pieces.map(([doc, start, end]) => padded(span(doc, start, end), seqLen))
  const bySize = [...pieces].sort((a, b) => b[2] - b[1] - (a[2] - a[1]))
  const rows: PackedCell[][] = []
  for (const [doc, start, end] of bySize) {
    const size = end - start
    let target = -1
    for (const [r, row] of rows.entries()) {
      const room = seqLen - row.length
      if (room >= size && (target < 0 || room < seqLen - (rows[target] as PackedCell[]).length)) target = r
    }
    if (target < 0) rows.push(span(doc, start, end))
    else for (const v of span(doc, start, end)) (rows[target] as PackedCell[]).push(v)
  }
  return rows.map((row) => padded(row, seqLen))
}

/**
 * What a packing costs: padding cells, and tokens whose document continues from the previous sequence, which therefore
 * cannot see its own beginning.
 *
 * @param rows - The packed sequences.
 * @returns Counts of `padding` cells, real `tokens` and `cutOff` tokens.
 * @index function Padding and attention costs of a sequence packing.
 * @example
 * ```ts
 * import { packingCosts, packSequences } from 'omai-engine/nn'
 * packingCosts(packSequences([4, 3, 2, 5], 6, 'concatenate')) // => { padding: 4, tokens: 14, cutOff: 3 }
 * ```
 */
export function packingCosts(rows: readonly (readonly PackedCell[])[]): {
  padding: number
  tokens: number
  cutOff: number
} {
  let padding = 0
  let tokens = 0
  let cutOff = 0
  for (const row of rows) {
    const first = new Map<number, number>()
    for (const cell of row) {
      if (cell.doc < 0) {
        padding++
        continue
      }
      tokens++
      if (!first.has(cell.doc)) first.set(cell.doc, cell.pos)
      if ((first.get(cell.doc) ?? 0) > 0) cutOff++
    }
  }
  return { padding, tokens, cutOff }
}

/**
 * The attention mask of one packed sequence: causal, and with `sameDocument` (default true) only within a document, so
 * packed documents do not attend to each other. Padding attends to nothing and is attended by nothing. Without
 * `sameDocument` the real tokens attend causally across document boundaries, as in plain concatenation.
 *
 * @param row - One sequence of cells, from {@link packSequences}.
 * @param options - `causal` (default true) and `sameDocument` (default true).
 * @returns A boolean tensor `[L, L]`, true where the query may attend to the key; see {@link attentionMask}.
 * @index function Attention mask separating documents packed into one sequence.
 * @example
 * ```ts
 * import { documentAttentionMask, packSequences } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * const [row] = packSequences([2, 1], 4, 'concatenate')
 * toArray(documentAttentionMask(row)).map((r) => r.join('')) // => ['1000', '1100', '0010', '0000']
 * ```
 */
export function documentAttentionMask(
  row: readonly PackedCell[],
  options: { readonly causal?: boolean; readonly sameDocument?: boolean } = {},
): ReturnType<typeof attentionMask> {
  const documents = row.map((cell) => (options.sameDocument === false ? Math.min(cell.doc, 0) : cell.doc))
  return attentionMask(row.length, {
    ...(options.causal === undefined ? {} : { causal: options.causal }),
    sameDocument: tensor(documents, { dtype: 'int32' }),
  })
}
