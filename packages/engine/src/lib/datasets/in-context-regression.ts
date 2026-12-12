/**
 * In-context linear regression as real-valued prompts (Garg et al., 2022; von Oswald et al., 2023): a task draws a weight
 * vector w ~ N(0, I) and inputs x ~ N(0, I), a prompt is n context tokens (x_i, y_i) and a query token (x_q, 0) with
 * y = w . x + noise, and the target is the query's y. The tokens are the input of a stack of linear self-attention layers;
 * `promptRidge` and `promptGradientDescent` are the learners it is compared to (ridge regression with the Bayes
 * penalty sigma^2 is optimal for this prior). The same prompts as quantised tokens are `inContextRegression`.
 */

import { OmaiError } from '../base/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import {
  add,
  concat,
  div,
  einsum,
  eye,
  mul,
  reshape,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  type Value,
  zeros,
} from '../tensor/index.ts'

/** Options of {@link linearRegressionPrompts}. */
export interface RegressionPromptOptions {
  /** The input dimension. */
  readonly d: number
  /** The number of context pairs per prompt. */
  readonly n: number
  /** The number of prompts (default 1). */
  readonly batch?: number
  /** The standard deviation of the noise on every y, the query's included (default 0). */
  readonly sigma?: number
  readonly key: Key
}

/** A batch of regression prompts with the tasks that made them. */
export interface RegressionPrompts {
  /** The prompts `[batch, n + 1, d + 1]`: n rows (x_i, y_i) and the query row (x_q, 0). */
  readonly tokens: Tensor
  /** The query's target y_q, noise included, `[batch]`. */
  readonly targets: Tensor
  /** The query's noiseless value w . x_q, `[batch]`. */
  readonly noiseless: Tensor
  /** The task weights `[batch, d]`. */
  readonly weights: Tensor
  /** The inputs including the query's `[batch, n + 1, d]`. */
  readonly x: Tensor
  /** The noisy targets of every row `[batch, n + 1]`. */
  readonly y: Tensor
}

/**
 * Prompts of in-context linear regression: for each of `batch` tasks, w ~ N(0, I_d), n + 1 inputs x ~ N(0, I_d) and
 * y = w . x + sigma eps; the prompt shows the first n pairs and the query input with a zero in the target slot.
 *
 * @param options - Dimension, context length, batch, noise and key.
 * @returns The tokens, the targets and the tasks.
 * @concept in-context-learning
 * @index dataset Real-valued in-context linear regression prompts, tokens and targets.
 * @example
 * ```ts
 * import { linearRegressionPrompts } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const p = linearRegressionPrompts({ d: 2, n: 5, batch: 4, key: key(0) })
 * p.tokens.shape // => [4, 6, 3]
 * ```
 */
export function linearRegressionPrompts(options: RegressionPromptOptions): RegressionPrompts {
  const { d, n, key } = options
  const batch = options.batch ?? 1
  const sigma = options.sigma ?? 0
  const weights = normal(foldIn(key, 0), [batch, d])
  const x = normal(foldIn(key, 1), [batch, n + 1, d])
  const clean = einsum('bnd,bd->bn', x, weights)
  const y = sigma === 0 ? clean : add(clean, mul(normal(foldIn(key, 2), [batch, n + 1]), sigma))
  const context = concat([sliceAxis(x, 1, 0, n), reshape(sliceAxis(y, 1, 0, n), [batch, n, 1])], 2)
  const query = concat([sliceAxis(x, 1, n, n + 1), zeros([batch, 1, 1])], 2)
  return {
    tokens: concat([context, query], 1) as Tensor,
    targets: reshape(sliceAxis(y, 1, n, n + 1), [batch]) as Tensor,
    noiseless: reshape(sliceAxis(clean, 1, n, n + 1), [batch]) as Tensor,
    weights,
    x,
    y: y as Tensor,
  }
}

/** The context inputs, the context targets and the query inputs of prompt tokens `[batch, n + 1, d + 1]`. */
function parts(tokens: TensorLike): { xs: Value; ys: Value; xq: Value } {
  const t = tokens as Value
  const [, T, width] = t.shape
  if (t.shape.length !== 3 || (T ?? 0) < 2)
    throw new OmaiError('shape', 'prompts: expected tokens [batch, n + 1, d + 1]')
  const n = (T ?? 1) - 1
  const d = (width ?? 1) - 1
  return {
    xs: sliceAxis(sliceAxis(t, 1, 0, n), 2, 0, d),
    ys: reshape(sliceAxis(sliceAxis(t, 1, 0, n), 2, d, d + 1), [t.shape[0] ?? 1, n]),
    xq: reshape(sliceAxis(sliceAxis(t, 1, n, n + 1), 2, 0, d), [t.shape[0] ?? 1, d]),
  }
}

/**
 * Ridge regression on each prompt's context, evaluated at its query: w = (X^T X + lambda I)^-1 X^T y. With lambda = sigma^2
 * it is the Bayes-optimal prediction for the prior w ~ N(0, I); with a tiny lambda it is least squares.
 *
 * @param tokens - Prompt tokens `[batch, n + 1, d + 1]`.
 * @param lambda - The penalty (default 1e-8, least squares for n at least d).
 * @returns The predictions `[batch]`.
 * @throws OmaiError with code `shape` for tokens that are not three-dimensional with a query row.
 * @concept in-context-learning
 * @index function Ridge regression on each prompt's context, evaluated at its query.
 * @example
 * ```ts
 * import { promptRidge } from 'omai-engine/datasets'
 * import { toArray, tensor } from 'omai-engine/tensor'
 * // Context (x, y) = (1, 2), (2, 4); the query x = 3; least squares gives w = 2 and the prediction 6.
 * toArray(promptRidge(tensor([[[1, 2], [2, 4], [3, 0]]]), 0)).map((v) => Math.round(v * 1e6) / 1e6) // => [6]
 * ```
 */
export function promptRidge(tokens: TensorLike, lambda = 1e-8): Tensor {
  const { xs, ys, xq } = parts(tokens)
  const d = xs.shape[2] ?? 1
  const gram = add(einsum('bnd,bne->bde', xs, xs), mul(eye(d), lambda))
  const w = reshape(solve(gram, reshape(einsum('bnd,bn->bd', xs, ys), [xs.shape[0] ?? 1, d, 1])), [-1, d])
  return sum(mul(w, xq), 1) as Tensor
}

/**
 * Gradient descent on each prompt's context from w = 0, evaluated at its query: `steps` steps of size `rate` on the mean
 * of (y_i - w . x_i)^2 / 2, w <- w + (rate / n) sum_i (y_i - w . x_i) x_i.
 *
 * @param tokens - Prompt tokens `[batch, n + 1, d + 1]`.
 * @param options - The step size (default 0.1) and the number of steps (default 1).
 * @returns The predictions `[batch]`.
 * @throws OmaiError with code `shape` for tokens that are not three-dimensional with a query row.
 * @concept in-context-learning
 * @index function Gradient descent on each prompt's context, evaluated at its query.
 * @example
 * ```ts
 * import { promptGradientDescent } from 'omai-engine/datasets'
 * import { toArray, tensor } from 'omai-engine/tensor'
 * // One step at rate 0.5 from w = 0 on (2, 3): w = 0.5 * 3 * 2 = 3; the query x = 1 gives 3.
 * toArray(promptGradientDescent(tensor([[[2, 3], [1, 0]]]), { rate: 0.5 })) // => [3]
 * ```
 */
export function promptGradientDescent(
  tokens: TensorLike,
  options: { readonly rate?: number; readonly steps?: number } = {},
): Tensor {
  const { xs, ys, xq } = parts(tokens)
  const [b, n, d] = xs.shape as [number, number, number]
  let w: Value = zeros([b, d])
  for (let s = 0; s < (options.steps ?? 1); s++) {
    const residual = sub(ys, einsum('bnd,bd->bn', xs, w))
    w = add(w, mul(div(einsum('bnd,bn->bd', xs, residual), n), options.rate ?? 0.1))
  }
  return sum(mul(w, xq), 1) as Tensor
}
