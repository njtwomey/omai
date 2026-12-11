/**
 * The classical attention score functions of sequence-to-sequence models and the weights made from them: the dot,
 * scaled dot, general (bilinear) and additive (Bahdanau, Luong's concat) scores between decoder states and encoder
 * states, and the softmax over source positions, optionally restricted to Luong's local window around a predicted
 * centre. They are written on tensors, so the score parameters and the window centres can be traced and trained.
 */

import { OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  div,
  exp,
  expandDims,
  lessEqual,
  logicalAnd,
  matmul,
  mul,
  neg,
  promoteFloat,
  softmax,
  square,
  sum,
  swapaxes,
  type TensorLike,
  tanh,
  type Value,
} from '../../tensor/index.ts'
import { maskedSoftmax } from './attention.ts'

/** The score functions of {@link attentionScore}. */
export type ScoreKind = 'dot' | 'scaled-dot' | 'general' | 'additive'

/** The parameters of the scores that have some: `general` uses `W`, `additive` uses `Wq`, `Wk` and `v`. */
export interface ScoreParams {
  /** general: `[d_q, d_k]`, the score is `q^T W k`. */
  readonly W?: TensorLike
  /** additive: `[hidden, d_q]`. */
  readonly Wq?: TensorLike
  /** additive: `[hidden, d_k]`. */
  readonly Wk?: TensorLike
  /** additive: `[hidden]`, the score is `v^T tanh(Wq q + Wk k)`. */
  readonly v?: TensorLike
}

const fl = (x: TensorLike): Value => promoteFloat(x)[0] as Value

const need = (params: ScoreParams, kind: ScoreKind, ...names: (keyof ScoreParams)[]): Value[] =>
  names.map((name) => {
    const p = params[name]
    if (p === undefined) throw new OmaiError('value', `attentionScore: the ${kind} score needs params.${name}`)
    return fl(p)
  })

/**
 * The score of each query against each key under one of the classical score functions (Luong, Pham and Manning 2015;
 * Bahdanau, Cho and Bengio 2015; Vaswani et al. 2017): `dot` is `q . k`, `scaled-dot` that over `sqrt(d_k)`, `general`
 * the bilinear `q^T W k` and `additive` the one-layer network `v^T tanh(W_q q + W_k k)`.
 *
 * @param kind - The score function.
 * @param queries - Decoder states `[..., T, d_q]`.
 * @param keys - Encoder states `[..., S, d_k]` (the same leading axes).
 * @param params - The parameters of `general` and `additive`; may be traced values, so they train under `grad`.
 * @returns The scores `[..., T, S]`.
 * @throws OmaiError (`shape`) for widths a score cannot combine, (`value`) for missing parameters.
 * @reference Luong, Pham and Manning (2015), Effective approaches to attention-based neural machine translation.
 * @index function Dot, scaled dot, general and additive attention scores on tensors.
 * @example
 * ```ts
 * import { attentionScore } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(attentionScore('dot', [[1, 2]], [[1, 0], [0, 1], [1, 1]])) // => [[1, 2, 3]]
 * toArray(attentionScore('general', [[1, 2]], [[1, 0], [0, 1]], { W: [[0, 1], [1, 0]] })) // => [[2, 1]]
 * ```
 */
export function attentionScore(
  kind: ScoreKind,
  queries: TensorLike,
  keys: TensorLike,
  params: ScoreParams = {},
): Value {
  const [q, k] = promoteFloat(queries, keys) as [Value, Value]
  if (q.shape.length < 2 || k.shape.length < 2)
    throw new OmaiError('shape', 'attentionScore: queries and keys need a position and a feature axis')
  const dq = q.shape[q.shape.length - 1] as number
  const dk = k.shape[k.shape.length - 1] as number
  const transposed = swapaxes(k, -1, -2)
  if (kind === 'dot' || kind === 'scaled-dot') {
    if (dq !== dk)
      throw new OmaiError('shape', `attentionScore: the ${kind} score needs equal widths, got ${dq} and ${dk}`)
    const dots = matmul(q, transposed)
    return kind === 'dot' ? dots : div(dots, Math.sqrt(dk))
  }
  if (kind === 'general') {
    const [w] = need(params, kind, 'W') as [Value]
    if (w.shape.length !== 2 || w.shape[0] !== dq || w.shape[1] !== dk)
      throw new OmaiError('shape', `attentionScore: W must be [${dq}, ${dk}], got [${w.shape.join(', ')}]`)
    return matmul(matmul(q, w), transposed)
  }
  const [wq, wk, v] = need(params, kind, 'Wq', 'Wk', 'v') as [Value, Value, Value]
  const hidden = v.shape[0]
  if (
    v.shape.length !== 1 ||
    wq.shape[0] !== hidden ||
    wk.shape[0] !== hidden ||
    wq.shape[1] !== dq ||
    wk.shape[1] !== dk
  )
    throw new OmaiError(
      'shape',
      `attentionScore: additive needs Wq [h, ${dq}], Wk [h, ${dk}] and v [h], got [${wq.shape.join(', ')}], [${wk.shape.join(', ')}] and [${v.shape.join(', ')}]`,
    )
  const fromQuery = expandDims(matmul(q, swapaxes(wq, 0, 1)), -2)
  const fromKey = expandDims(matmul(k, swapaxes(wk, 0, 1)), -3)
  return sum(mul(tanh(add(fromQuery, fromKey)), v), -1)
}

/** Luong's local window of {@link attentionWeights}: the source positions within `halfWidth` of each query's centre. */
export interface LocalWindow {
  /** The aligned source position of each query, `[..., T]` (positions are numbered from 0); may be traced. */
  readonly centres: TensorLike
  /** The half width D of the window `[p - D, p + D]`; the Gaussian has standard deviation D / 2. */
  readonly halfWidth: number
}

/**
 * The attention weights over source positions from scores: the softmax over all positions (global attention), over
 * those a mask allows, or Luong's local-p weights, the softmax over the window `[p - D, p + D]` multiplied by
 * `exp(-(s - p)^2 / (2 (D / 2)^2))` and zero outside it, so a row sums to less than one.
 *
 * @param scores - `[..., T, S]`.
 * @param options - `mask` (true = take part, broadcastable to the scores) and `local`, the window.
 * @returns The weights `[..., T, S]`; a row with nothing allowed is all zeros. Differentiable in the scores and in the
 *   window centres (through the Gaussian).
 * @throws OmaiError (`value`) for a window half width that is not positive.
 * @index function Attention weights from scores: softmax, masked, or Luong's local window.
 * @example
 * ```ts
 * import { attentionWeights } from 'omai-engine/nn'
 * import { toArray, toFlat } from 'omai-engine/tensor'
 * toArray(attentionWeights([[0, 0, 0, 0]])) // => [[0.25, 0.25, 0.25, 0.25]]
 * // Positions 0 to 2 are in the window around 1; the Gaussian (sigma 0.5) takes weight from the outer two.
 * toFlat(attentionWeights([[0, 0, 0, 0]], { local: { centres: [1], halfWidth: 1 } })).map((w) => w.toFixed(4)) // => ['0.0451', '0.3333', '0.0451', '0.0000']
 * ```
 */
export function attentionWeights(
  scores: TensorLike,
  options: { readonly mask?: TensorLike; readonly local?: LocalWindow } = {},
): Value {
  const s = fl(scores)
  let allowed = options.mask === undefined ? undefined : asTensor(options.mask, 'bool')
  let gaussian: Value | undefined
  if (options.local !== undefined) {
    const { centres, halfWidth } = options.local
    if (!(halfWidth > 0))
      throw new OmaiError('value', `attentionWeights: the window half width must be positive, got ${halfWidth}`)
    const offset = add(arange(s.shape[s.shape.length - 1] as number), neg(expandDims(fl(centres), -1)))
    const inside = lessEqual(abs(offset), halfWidth)
    allowed = allowed === undefined ? inside : logicalAnd(allowed, inside)
    gaussian = exp(div(neg(square(offset)), 2 * (halfWidth / 2) ** 2))
  }
  const weights = allowed === undefined ? softmax(s, -1) : maskedSoftmax(s, allowed)
  return gaussian === undefined ? weights : mul(weights, gaussian)
}
