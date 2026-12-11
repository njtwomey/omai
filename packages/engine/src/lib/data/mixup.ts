/**
 * Mixup of a feature matrix (Zhang et al., 2018): each row is blended with a partner row drawn by a random
 * permutation of the batch, x' = lambda x + (1 - lambda) x_partner with lambda ~ Beta(alpha, alpha) per row, and the
 * targets are blended with the same weights. The batch the model trains on is `x` against the soft targets `y` (a
 * cross-entropy with probability targets); `withMixup` of the image modifiers does the same for images with their
 * labels.
 */

import { OmaiError } from '../base/index.ts'
import { beta, foldIn, type Key, permutation } from '../random/index.ts'
import {
  add,
  asTensor,
  mul,
  oneHot,
  reshape,
  sub,
  type Tensor,
  type TensorLike,
  take,
  type Value,
} from '../tensor/index.ts'

/** What {@link mixupBatch} returns. */
export interface MixupBatch {
  /** The mixed rows, the shape of the input. */
  readonly x: Value
  /** The mixed targets `[n, classes]`: lambda e_y + (1 - lambda) e_(y of the partner), rows that sum to 1. */
  readonly y: Value
  /** The weight each row kept of itself `[n, 1]`. */
  readonly lambda: Value
  /** The row each one was mixed with `[n]`. */
  readonly partner: Value
}

/**
 * One mixup batch of rows `x` with integer labels or soft targets `y`. The weights are
 * `beta(foldIn(key, 0), [n], alpha, alpha)` and the partners `permutation(foldIn(key, 1), n)`. A small alpha mixes
 * rarely and sharply (lambda near 0 or 1), alpha = 1 draws lambda uniformly, a large alpha mixes evenly (lambda near
 * 1/2).
 *
 * @param key - Randomness for the weights and the partners.
 * @param x - Rows `[n, ...]` (a feature matrix, or any batch whose first axis is the example).
 * @param y - Integer labels `[n]`, or soft targets `[n, classes]` already (rows of a previous mix).
 * @param classes - The number of classes (the width of the soft targets).
 * @param alpha - The concentration of the Beta(alpha, alpha) draw of lambda (positive).
 * @returns The mixed rows and targets with the draws that made them.
 * @throws OmaiError with code `value` for a non-positive `alpha` or `classes`, and `shape` when `y` does not have
 *   one entry (or one row of `classes` entries) per row of `x`.
 * @concept data-augmentation
 * @index function Mixup of a feature matrix: mixed rows, soft targets, lambda and partners.
 * @example
 * ```ts
 * import { mixupBatch } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { tensor } from 'omai-engine/tensor'
 * const mixed = mixupBatch(key(0), tensor([[0, 0], [1, 1], [2, 0]]), tensor([0, 1, 1], { dtype: 'int32' }), 2, 1)
 * mixed.x.shape // => [3, 2]
 * mixed.y.shape // => [3, 2]
 * ```
 */
export function mixupBatch(key: Key, x: TensorLike, y: TensorLike, classes: number, alpha: number): MixupBatch {
  if (!(alpha > 0)) throw new OmaiError('value', `mixupBatch: alpha must be positive, got ${alpha}`)
  if (!Number.isInteger(classes) || classes < 1)
    throw new OmaiError('value', `mixupBatch: classes must be a positive integer, got ${classes}`)
  const features = asTensor(x) as Tensor
  const labels = asTensor(y) as Tensor
  const n = features.shape[0] ?? 0
  const soft = labels.shape.length === 2 && labels.shape[1] === classes
  if (labels.shape[0] !== n || !(labels.shape.length === 1 || soft))
    throw new OmaiError(
      'shape',
      `mixupBatch: y must be [${n}] labels or [${n}, ${classes}] targets, got [${labels.shape.join(', ')}]`,
    )
  const lambda = reshape(beta(foldIn(key, 0), [n], alpha, alpha), [n, 1])
  const partner = permutation(foldIn(key, 1), n)
  const keep = reshape(lambda, [n, ...features.shape.slice(1).map(() => 1)])
  const mixedX = add(mul(keep, features), mul(sub(1, keep), take(features, partner, 0)))
  const targets = soft ? labels : oneHot(labels, classes)
  const mixedY = add(mul(lambda, targets), mul(sub(1, lambda), take(targets, partner, 0)))
  return { x: mixedX, y: mixedY, lambda, partner }
}
