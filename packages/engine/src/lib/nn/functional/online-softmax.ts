/**
 * The online softmax of FlashAttention (Milakov and Gimelshein 2018, Dao et al. 2022): attention over the keys one
 * block at a time, keeping for each query only a running maximum, a running normaliser and a running unnormalised
 * output, so no row of the score matrix is ever held whole. Merging a block of scores rescales what was accumulated
 * by the change of the maximum and adds the block, and after the last block the output is exact softmax attention.
 * Blocked and fused attention kernels, ring attention over devices and flash decoding over key splits all fold keys in
 * with this one step.
 */
import {
  add,
  asTensor,
  div,
  equal,
  exp,
  expandDims,
  full,
  isfinite,
  logicalAnd,
  matmul,
  max,
  maximum,
  mul,
  promoteFloat,
  sub,
  sum,
  type TensorLike,
  toVector,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'

/** The running state of an online softmax over the keys seen so far, for `n` queries with values of width `dv`. */
export interface OnlineSoftmaxState {
  /** The largest score seen by each query `[..., n]`, minus infinity before it has seen any key. */
  readonly max: Value
  /** The sum over the keys seen of exp(score - max) `[..., n]`. */
  readonly normaliser: Value
  /** The sum over the keys seen of exp(score - max) times the value `[..., n, dv]`. */
  readonly accumulator: Value
}

/**
 * The state of queries that have seen no keys.
 *
 * @param queries - The number of queries n.
 * @param valueWidth - The width of a value, dv.
 * @param batch - Leading batch dimensions (default none).
 * @returns The empty state: maximum minus infinity, normaliser and accumulator zero.
 * @concept flash-attention
 * @index function Initial state of online softmax attention.
 * @example
 * ```ts
 * import { onlineSoftmaxInit } from 'omai-engine/nn'
 * onlineSoftmaxInit(3, 2).accumulator.shape // => [3, 2]
 * ```
 */
export function onlineSoftmaxInit(queries: number, valueWidth: number, batch: TensorLike = []): OnlineSoftmaxState {
  const batchFlat = toVector(batch, 'onlineSoftmaxInit')
  return {
    max: full([...batchFlat, queries], Number.NEGATIVE_INFINITY),
    normaliser: zeros([...batchFlat, queries]),
    accumulator: zeros([...batchFlat, queries, valueWidth]),
  }
}

/**
 * Fold a block of keys into an online softmax: with block scores s and values v, the new maximum is m' = max(m, max s),
 * the normaliser becomes e^(m - m') l + sum e^(s - m') and the accumulator e^(m - m') a + sum e^(s - m') v. The state
 * after any sequence of blocks, in any order, is that of all their keys at once (up to rounding), so it is exact
 * attention however the keys were split. Scores that are minus infinity (or false in `mask`) take no part, and a query
 * whose block has none of them keeps its state. Differentiable, with no NaN gradients through masked scores.
 *
 * @param state - The state so far.
 * @param scores - Scaled query-key scores of the block `[..., n, m]`.
 * @param values - The block's values `[..., m, dv]`.
 * @param mask - Optional boolean mask broadcastable to the scores, true where the key takes part.
 * @returns The new state.
 * @concept flash-attention
 * @index function Fold a block of keys into an online softmax state (FlashAttention's merge).
 * @reference Dao, Fu, Ermon, Rudra and Re (2022), FlashAttention: fast and memory-efficient exact attention.
 * @example
 * ```ts
 * import { onlineSoftmaxInit, onlineSoftmaxMerge, onlineSoftmaxOutput } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // One query with scores [0, 0] over values [1] and [3], read in two blocks.
 * const first = onlineSoftmaxMerge(onlineSoftmaxInit(1, 1), [[0]], [[1]])
 * const second = onlineSoftmaxMerge(first, [[0]], [[3]])
 * toArray(onlineSoftmaxOutput(second)) // => [[2]]
 * ```
 */
export function onlineSoftmaxMerge(
  state: OnlineSoftmaxState,
  scores: TensorLike,
  values: TensorLike,
  mask?: TensorLike,
): OnlineSoftmaxState {
  const [z, v] = promoteFloat(scores, values) as [Value, Value]
  const finite = isfinite(z)
  const takes = mask === undefined ? finite : logicalAnd(asTensor(mask, 'bool'), finite)
  const blockMax = max(where(takes, z, Number.NEGATIVE_INFINITY), -1)
  const newMax = maximum(state.max, blockMax)
  // A shift of zero where nothing has been seen keeps exp finite; every term it multiplies is zero.
  const shift = where(isfinite(newMax), newMax, 0)
  const was = where(isfinite(state.max), state.max, shift)
  const decay = where(isfinite(state.max), exp(sub(was, shift)), 0)
  const column = expandDims(shift, -1)
  // Masked scores are replaced by the shift before the exp, so no infinite value reaches the backward pass.
  const weights = where(takes, exp(sub(where(takes, z, column), column)), 0)
  return {
    max: newMax,
    normaliser: add(mul(decay, state.normaliser), sum(weights, -1)),
    accumulator: add(mul(expandDims(decay, -1), state.accumulator), matmul(weights, v)),
  }
}

/**
 * The attention output of an online softmax state: the accumulator divided by the normaliser (zero for a query that has
 * seen no key).
 *
 * @param state - The state.
 * @returns The output `[..., n, dv]`.
 * @concept flash-attention
 * @index function Attention output of an online softmax state.
 * @example
 * ```ts
 * import { onlineSoftmaxInit, onlineSoftmaxOutput } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(onlineSoftmaxOutput(onlineSoftmaxInit(2, 1))) // => [[0], [0]]
 * ```
 */
export function onlineSoftmaxOutput(state: OnlineSoftmaxState): Value {
  const seen = expandDims(where(equal(state.normaliser, 0), 1, state.normaliser), -1)
  return div(state.accumulator, seen)
}
