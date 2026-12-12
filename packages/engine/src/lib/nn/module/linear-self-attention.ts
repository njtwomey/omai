/**
 * Linear (softmax-free) self-attention, the layer of the in-context-learning theory of transformers (von Oswald et al.,
 * 2023): every token is updated by z_j <- z_j + (1/n) P sum_i z_i (z_i^T Q z_j), the sum over the n context tokens, with
 * no normalisation and no nonlinearity. A stack of these layers can implement gradient descent on a regression problem
 * written in the prompt, which `lsaGradientDescent` constructs exactly. The last `queries` tokens are not attended to
 * (they are the questions: a query token carries an input and a blank target), so with one query a prompt of n pairs and
 * a query is a sequence of n + 1 tokens and the prediction is the last coordinate of the last token.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key, normal } from '../../random/index.ts'
import { add, div, einsum, eye, mul, reshape, sliceAxis, sub, type Value } from '../../tensor/index.ts'
import { Sequential } from './containers.ts'
import { initKey, Module, type Params } from './module.ts'

/** Options of {@link LinearSelfAttention}. */
export interface LinearSelfAttentionOptions {
  /** Attention heads, each with its own P and Q, their updates summed (default 1). */
  readonly heads?: number
  /** Trailing query tokens that attend to the context but are not attended to (default 1; 0 attends to every token). */
  readonly queries?: number
  /** The standard deviation of the initial P and Q (default 0.1, as the in-context-regression experiments use). */
  readonly scale?: number
  readonly key?: Key
}

/**
 * A linear self-attention layer on tokens `[batch, tokens, dim]`: each token z_j gets the residual update (1/n) sum over
 * heads of P_h Z^T (Z Q_h z_j), where Z holds the n context tokens (all but the last `queries` tokens). It has no
 * softmax, no projections to a head width and no normalisation, only the two matrices P and Q per head.
 *
 * @concept modules
 * @index module Linear self-attention layer without softmax, for in-context regression.
 * @example
 * ```ts
 * import { LinearSelfAttention } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * new LinearSelfAttention(3, { key: key(0) }).forward([[[1, 2, 3], [0, 1, 0], [1, 0, 0]]]).shape // => [1, 3, 3]
 * ```
 */
export class LinearSelfAttention extends Module<Value, Value> {
  readonly kind = 'LinearSelfAttention'
  readonly dim: number
  readonly heads: number
  readonly queries: number
  readonly scale: number

  constructor(dim: number, options: LinearSelfAttentionOptions = {}) {
    super()
    this.dim = dim
    this.heads = options.heads ?? 1
    this.queries = options.queries ?? 1
    this.scale = options.scale ?? 0.1
    this.params = this.initParams(initKey('LinearSelfAttention', options.key))
  }

  override initParams(key: Key): Params {
    const shape = [this.heads, this.dim, this.dim]
    return {
      P: mul(normal(foldIn(key, 0), shape), this.scale),
      Q: mul(normal(foldIn(key, 1), shape), this.scale),
    }
  }

  apply(params: Params, x: Value): Value {
    const T = x.shape[1] ?? 0
    const n = T - this.queries
    if (x.shape.length !== 3 || x.shape[2] !== this.dim || n < 1) {
      throw new OmaiError(
        'shape',
        `LinearSelfAttention: expected [batch, tokens, ${this.dim}] with at least one context token before the ${this.queries} queries, got [${x.shape.join(', ')}]`,
      )
    }
    const context = sliceAxis(x, 1, 0, n)
    // scores[b, h, i, j] = z_i^T Q_h z_j; the update of token j is (1/n) P_h sum_i z_i scores[b, h, i, j].
    const scores = einsum('bhne,bte->bhnt', einsum('bnd,hde->bhne', context, params['Q'] as Value), x)
    const delta = einsum('bnd,bhnt->bhdt', context, scores)
    return add(x, div(einsum('hed,bhdt->bte', params['P'] as Value, delta), n))
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }

  override extraRepr(): string {
    return `dim=${this.dim}, heads=${this.heads}, queries=${this.queries}`
  }
}

/**
 * A stack of linear self-attention layers, as the in-context regression studies use (the layers are residual, so they
 * compose in a `Sequential`).
 *
 * @param dim - The token width.
 * @param layers - The number of layers.
 * @param options - Heads, queries and scale as {@link LinearSelfAttention}; the key is folded by the layer.
 * @returns The stack.
 * @concept modules
 * @index module Stack of linear self-attention layers for in-context regression.
 * @example
 * ```ts
 * import { linearSelfAttentionStack } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * linearSelfAttentionStack(4, 3, { key: key(0) }).parameterCount() // => 96
 * ```
 */
export function linearSelfAttentionStack(
  dim: number,
  layers: number,
  options: LinearSelfAttentionOptions = {},
): Sequential {
  const mods = Array.from(
    { length: layers },
    (_, l) =>
      new LinearSelfAttention(dim, {
        ...options,
        ...(options.key === undefined ? {} : { key: foldIn(options.key, l) }),
      }),
  )
  return new Sequential(...mods)
}

/**
 * The prediction a prompt's query token carries after the layers: its last coordinate (the target slot, blank at the
 * input).
 *
 * @param tokens - Tokens after the layers `[batch, tokens, dim]`.
 * @returns The last coordinate of the last token, `[batch]`.
 * @concept modules
 * @index function Prediction read from a prompt's query token.
 * @example
 * ```ts
 * import { queryReadout } from 'omai-engine/nn'
 * import { toArray, tensor } from 'omai-engine/tensor'
 * toArray(queryReadout(tensor([[[1, 2], [3, 4]]]))) // => [4]
 * ```
 */
export function queryReadout(tokens: Value): Value {
  const [b, T, d] = tokens.shape
  return reshape(sliceAxis(sliceAxis(tokens, 1, (T ?? 1) - 1, T ?? 1), 2, (d ?? 1) - 1, d ?? 1), [b ?? 1])
}

/**
 * The parameters of `layers` linear self-attention layers (a `linearSelfAttentionStack(d + 1, layers)`, one head) that run
 * gradient descent on the regression in the prompt (the construction of von Oswald et al., 2023): P = -rate e_y e_y^T acts
 * only on the target coordinate and Q = diag(1, ..., 1, 0) reads the inputs, so each layer replaces every target by its
 * residual under one more step w <- w + (rate / n) sum_i (y_i - w . x_i) x_i from w = 0 on the context, and the query
 * token's target slot holds minus the prediction w . x_q of the steps taken: the prediction of the layers is minus
 * `queryReadout`. Layers trained from random weights tend to find something of this kind.
 *
 * @param d - The input dimension (the token width is d + 1).
 * @param options - The number of layers (default 1) and the step size of each (default 0.1).
 * @returns The parameter tree for the stack.
 * @concept modules
 * @index function Linear self-attention weights that perform gradient descent.
 * @example
 * ```ts
 * import { linearSelfAttentionStack, lsaGradientDescent, queryReadout } from 'omai-engine/nn'
 * import { item, tensor } from 'omai-engine/tensor'
 * // One context pair (x, y) = (2, 3) and a query x = 1: w = rate * y * x / 1 = 0.5 * 3 * 2 = 3, prediction 3.
 * const stack = linearSelfAttentionStack(2, 1)
 * const out = stack.apply(lsaGradientDescent(1, { rate: 0.5 }), tensor([[[2, 3], [1, 0]]]))
 * -item(queryReadout(out)) // => 3
 * ```
 */
export function lsaGradientDescent(
  d: number,
  options: { readonly layers?: number; readonly rate?: number } = {},
): Params {
  const rate = options.rate ?? 0.1
  const layers = options.layers ?? 1
  const identity = eye(d + 1)
  const target = reshape(sliceAxis(identity, 0, d, d + 1), [d + 1])
  const targetOnly = einsum('i,j->ij', target, target)
  const P = reshape(mul(targetOnly, -rate), [1, d + 1, d + 1])
  const Q = reshape(sub(identity, targetOnly), [1, d + 1, d + 1])
  return Object.fromEntries(Array.from({ length: layers }, (_, l) => [String(l), { P, Q }]))
}
