/**
 * Attention masks from the structure of a sequence: causal masks cut at document boundaries (documents packed into one
 * training sequence must not attend to each other) and with bidirectional spans inside a causal sequence (the patches of an
 * image in a text-and-image model, the prefix of a prefix language model). The masks are boolean tensors, true where a
 * query may attend to a key, for the `mask` of `attention`.
 */

import { OmaiError } from '../../base/index.ts'
import {
  arange,
  asTensor,
  equal,
  expandDims,
  greaterEqual,
  less,
  lessEqual,
  logicalAnd,
  logicalOr,
  type Tensor,
  type TensorLike,
  zeros,
} from '../../tensor/index.ts'

/** Options of {@link attentionMask}. */
export interface AttentionMaskOptions {
  /** A query sees only keys at its own or an earlier position (default true). */
  readonly causal?: boolean
  /**
   * The document of every position, an integer vector of the sequence's length: a query sees only keys of its own
   * document. A negative id marks padding, which attends to nothing and is attended by nothing.
   */
  readonly sameDocument?: TensorLike
  /**
   * Spans `[start, end)` of positions that attend to each other in both directions even in a causal sequence (full
   * attention among the patches of one image; a prefix language model's prefix). A position outside the spans keeps the
   * causal rule.
   */
  readonly bidirectional?: readonly (readonly [start: number, end: number])[]
}

/**
 * The attention mask of a sequence of a given length: causal (or full) attention, with bidirectional spans added and
 * everything restricted to the same document. Entry `[i, j]` is true when query i may attend to key j.
 *
 * @param length - The sequence length.
 * @param options - `causal` (default true), `sameDocument` (a document id per position, negative for padding) and
 *   `bidirectional` (spans `[start, end)`).
 * @returns A boolean tensor `[length, length]`.
 * @throws OmaiError (`shape`) for document ids that are not a vector of the sequence's length, (`value`) for a span that
 *   is empty or reaches outside the sequence.
 * @index function Causal attention mask with document boundaries and bidirectional spans.
 * @example
 * ```ts
 * import { attentionMask } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * const rows = (m: ReturnType<typeof attentionMask>) => toArray(m).map((r) => r.join(''))
 * // Two documents of two tokens packed in one row: causal within each, nothing across.
 * rows(attentionMask(4, { sameDocument: [0, 0, 1, 1] })) // => ['1000', '1100', '0010', '0011']
 * // Text, then a two-patch image whose patches see each other, then text: causal except between the patches.
 * rows(attentionMask(4, { bidirectional: [[1, 3]] })) // => ['1000', '1110', '1110', '1111']
 */
export function attentionMask(length: number, options: AttentionMaskOptions = {}): Tensor<'bool'> {
  if (!Number.isInteger(length) || length < 0)
    throw new OmaiError('value', `attentionMask: the length must be a non-negative integer, got ${length}`)
  const positions = arange(length)
  const query = expandDims(positions, 1)
  const key = expandDims(positions, 0)
  let allowed = options.causal === false ? lessEqual(zeros([length, length]), 0) : lessEqual(key, query)
  for (const [start, end] of options.bidirectional ?? []) {
    if (!(Number.isInteger(start) && Number.isInteger(end) && start >= 0 && start < end && end <= length))
      throw new OmaiError(
        'value',
        `attentionMask: a bidirectional span needs 0 <= start < end <= ${length}, got [${start}, ${end})`,
      )
    const inside = logicalAnd(greaterEqual(positions, start), less(positions, end))
    allowed = logicalOr(allowed, logicalAnd(expandDims(inside, 1), expandDims(inside, 0)))
  }
  if (options.sameDocument !== undefined) {
    const documents = asTensor(options.sameDocument, 'int32')
    if (documents.shape.length !== 1 || documents.shape[0] !== length)
      throw new OmaiError(
        'shape',
        `attentionMask: sameDocument needs ${length} ids, got shape [${documents.shape.join(', ')}]`,
      )
    const real = greaterEqual(documents, 0)
    const same = equal(expandDims(documents, 1), expandDims(documents, 0))
    allowed = logicalAnd(allowed, logicalAnd(same, logicalAnd(expandDims(real, 1), expandDims(real, 0))))
  }
  return asTensor(allowed, 'bool') as Tensor<'bool'>
}
