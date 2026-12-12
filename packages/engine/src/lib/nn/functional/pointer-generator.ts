/**
 * The pointer-generator output distribution (See, Liu and Manning 2017): a mixture of generating a word from the
 * vocabulary and copying one from the source, over a vocabulary extended by the source's out-of-vocabulary words, and the
 * extended vocabulary itself. The mixture is a sum of tensor operations, so it is differentiable in the vocabulary
 * distribution, the attention and the gate.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  asTensor,
  broadcastTo,
  concat,
  mul,
  promoteFloat,
  scatterAdd,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../../tensor/index.ts'

/** The vocabulary extended by a source: the words, the id of each source word in them, and how many were added. */
export interface ExtendedVocabulary {
  /** The vocabulary followed by the source's words that are not in it, in order of first appearance. */
  readonly words: string[]
  /** The id of each source token in `words`, int32 `[n]`. */
  readonly sourceIds: Tensor<'int32'>
  /** The number of words added to the vocabulary. */
  readonly extra: number
}

/**
 * The vocabulary extended by the out-of-vocabulary words of one source (the copy mechanism's per-document vocabulary).
 *
 * @param vocab - The fixed vocabulary; a word's id is the position of its first occurrence.
 * @param source - The source tokens.
 * @returns The extended words, the id of every source token and the number of added words.
 * @index function Vocabulary extended with a source's out-of-vocabulary words.
 * @example
 * ```ts
 * import { extendedVocabulary } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * const e = extendedVocabulary(['the', 'cat', 'sat'], ['the', 'zorp', 'sat', 'zorp'])
 * [e.words, toArray(e.sourceIds), e.extra] // => [['the', 'cat', 'sat', 'zorp'], [0, 3, 2, 3], 1]
 * ```
 */
export function extendedVocabulary(vocab: readonly string[], source: readonly string[]): ExtendedVocabulary {
  const ids = new Map<string, number>()
  for (const [i, w] of vocab.entries()) if (!ids.has(w)) ids.set(w, i)
  const words = [...vocab]
  const sourceIds: number[] = []
  for (const w of source) {
    let id = ids.get(w)
    if (id === undefined) {
      id = words.length
      ids.set(w, id)
      words.push(w)
    }
    sourceIds.push(id)
  }
  return { words, sourceIds: tensor(sourceIds, { dtype: 'int32' }), extra: words.length - vocab.length }
}

/**
 * The pointer-generator distribution `P(w) = pGen Pvocab(w) + (1 - pGen) sum of the attention on the source positions
 * holding w` over the vocabulary extended by `extra` source-only words: the generation distribution padded with
 * zeros for them, plus the attention added into the ids of the source tokens.
 *
 * @param pVocab - The vocabulary distribution `[..., V]`.
 * @param attention - The attention over the source `[..., n]`.
 * @param sourceIds - The id of each source token in the extended vocabulary: `[n]`, or one row per leading index
 *   `[..., n]`; ids from V up are source-only words.
 * @param pGen - The probability of generating, a number or a tensor broadcastable to `[..., V + extra]` (`[..., 1]`).
 * @param extra - The number of source-only words.
 * @returns `[..., V + extra]`; it sums to one where `pVocab` and `attention` do. Differentiable in `pVocab`,
 *   `attention` and `pGen`.
 * @throws OmaiError (`value`) for an id outside the extended vocabulary or a negative `extra`, (`shape`) for ids that do
 *   not match the attention.
 * @reference See, Liu and Manning (2017), Get to the point: summarization with pointer-generator networks.
 * @index function Pointer-generator copy and generate mixture over an extended vocabulary.
 * @example
 * ```ts
 * import { pointerGeneratorMixture } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // Three words, a source of two tokens: the word 1 and a new word (id 3), copied with weights 0.25 and 0.75.
 * toArray(pointerGeneratorMixture([0.5, 0.25, 0.25], [0.25, 0.75], [1, 3], 0.5, 1)) // => [0.25, 0.25, 0.125, 0.375]
 * ```
 */
export function pointerGeneratorMixture(
  pVocab: TensorLike,
  attention: TensorLike,
  sourceIds: TensorLike,
  pGen: TensorLike,
  extra: number,
): Value {
  if (!Number.isInteger(extra) || extra < 0)
    throw new OmaiError('value', `pointerGeneratorMixture: extra must be a non-negative integer, got ${extra}`)
  const [p, a, gate] = promoteFloat(pVocab, attention, pGen) as [Value, Value, Value]
  const vocab = p.shape[p.shape.length - 1] as number
  const total = vocab + extra
  const ids = asTensor(sourceIds, 'int32')
  const n = a.shape[a.shape.length - 1] as number
  if (ids.shape[ids.shape.length - 1] !== n || (ids.shape.length !== 1 && ids.shape.length !== a.shape.length))
    throw new OmaiError(
      'shape',
      `pointerGeneratorMixture: source ids [${ids.shape.join(', ')}] do not match the attention [${a.shape.join(', ')}]`,
    )
  for (const id of toFlat(ids))
    if (id < 0 || id >= total)
      throw new OmaiError(
        'value',
        `pointerGeneratorMixture: source id ${id} is outside the extended vocabulary of ${total}`,
      )
  const copy = scatterAdd([...a.shape.slice(0, -1), total], broadcastTo(ids, a.shape), a, a.shape.length - 1)
  const padded = extra === 0 ? p : concat([p, zeros([...p.shape.slice(0, -1), extra])], -1)
  return add(mul(gate, padded), mul(sub(1, gate), copy))
}
